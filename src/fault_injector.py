"""Deterministic fault-injection proxy wrapping OrderBackend tools."""

from __future__ import annotations

import json
import random
import re
from typing import Any, Literal

from src.backend import BackendSchemaError, OrderBackend
from src.models import FaultEvent

ErrorMode = Literal["raw", "typed"]


class InjectedFaultError(Exception):
    """Base exception for deterministic injected or validated tool faults."""

    def __init__(
        self,
        *,
        error_type: str,
        retryable: bool,
        raw_message: str,
        invalid_fields: list[str] | None = None,
        expected_schema: dict[str, Any] | None = None,
        hint: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(raw_message)
        self.error_type = error_type
        self.retryable = retryable
        self.raw_message = raw_message
        self.invalid_fields = invalid_fields or []
        self.expected_schema = expected_schema
        self.hint = hint
        self.extra = extra or {}

    def to_typed_envelope(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_type": self.error_type,
            "retryable": self.retryable,
            "invalid_fields": self.invalid_fields,
            "expected_schema": self.expected_schema,
            "hint": self.hint,
        }
        payload.update(self.extra)
        return payload

    def format_for_policy(self, error_mode: ErrorMode) -> str:
        if error_mode == "raw":
            return self.raw_message
        return json.dumps(self.to_typed_envelope(), ensure_ascii=True)


class SimulatedTransientError(InjectedFaultError):
    """Transient timeout or HTTP 429 rate-limit error occurring before backend execution."""

    def __init__(self, subtype: Literal["timeout", "rate_limit"], tool: str, retry_after_ms: int) -> None:
        self.subtype = subtype
        if subtype == "rate_limit":
            raw = f"Error 429: Too Many Requests from {tool}"
            etype = "RateLimitError"
            hint = f"Transient HTTP 429 rate limit on {tool}. Safe to retry after brief backoff."
        else:
            raw = f"Error 504: Gateway Timeout calling {tool}"
            etype = "TransientTimeoutError"
            hint = f"Transient timeout before {tool} executed. Safe to retry with bounded cap."
        super().__init__(
            error_type=etype,
            retryable=True,
            raw_message=raw,
            hint=hint,
            extra={"http_status": 429 if subtype == "rate_limit" else 504, "retry_after_ms": retry_after_ms},
        )


class SimulatedSchemaError(InjectedFaultError):
    """Argument schema / contract validation failure."""

    def __init__(
        self,
        *,
        raw_message: str,
        invalid_fields: list[str],
        expected_schema: dict[str, Any],
        hint: str,
    ) -> None:
        super().__init__(
            error_type="SchemaValidationError",
            retryable=True,
            raw_message=raw_message,
            invalid_fields=invalid_fields,
            expected_schema=expected_schema,
            hint=hint,
        )


class SimulatedPostCommitTimeoutError(InjectedFaultError):
    """Ambiguous timeout raised AFTER backend SQLite write has already committed."""

    def __init__(self, tool: str, committed_result: dict[str, Any]) -> None:
        self.committed_result = committed_result
        super().__init__(
            error_type="AmbiguousWriteTimeout",
            retryable=True,
            raw_message=f"Error 504: Gateway Timeout calling {tool}",
            hint=(
                "Write request timed out after transmission; commit state is unknown. "
                "Reconcile order state via lookup_order before retrying to avoid duplicate writes."
            ),
            extra={"http_status": 504, "write_state": "unknown"},
        )


class FaultInjector:
    """Deterministic fault-injection proxy around OrderBackend."""

    def __init__(
        self,
        backend: OrderBackend,
        fault_schedule: list[FaultEvent],
        seed: int = 42,
    ) -> None:
        self.backend = backend
        self.fault_schedule = list(fault_schedule)
        self.seed = seed
        self.rng = random.Random(seed)
        self.tool_call_counts: dict[str, int] = {
            "lookup_order": 0,
            "check_policy": 0,
            "apply_order_action": 0,
        }
        self.valid_write_commits: int = 0
        self.fault_history: list[dict[str, Any]] = []

    def _check_transient(self, tool_name: str, attempt_num: int) -> None:
        for ev in self.fault_schedule:
            if ev.type == "transient" and ev.tool == tool_name and attempt_num in ev.on_calls:
                subtype = ev.subtype or "timeout"
                retry_after = self.rng.randint(150, 450)
                self.fault_history.append(
                    {
                        "tool": tool_name,
                        "attempt": attempt_num,
                        "fault_type": "transient",
                        "subtype": subtype,
                    }
                )
                raise SimulatedTransientError(subtype=subtype, tool=tool_name, retry_after_ms=retry_after)

    def _check_scheduled_schema(self, tool_name: str, arguments: dict[str, Any]) -> None:
        for ev in self.fault_schedule:
            if ev.type != "schema" or ev.tool != tool_name:
                continue
            field = ev.field
            if not field:
                continue
            val = arguments.get(field)
            violated = False
            expected_schema: dict[str, Any] = {}
            hint = ev.hint or f"Fix invalid argument '{field}'."

            if ev.rule == "exact_enum":
                allowed = ev.expected if isinstance(ev.expected, list) else [ev.expected]
                if val not in allowed:
                    violated = True
                    expected_schema = {field: {"type": "string", "enum": allowed}}
            elif ev.rule == "max_value":
                max_v = float(ev.expected)
                if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) > max_v + 1e-6 or float(val) <= 0:
                    violated = True
                    expected_schema = {
                        field: {"type": "number", "exclusiveMinimum": 0.0, "maximum": max_v}
                    }
            elif ev.rule == "regex":
                pattern = str(ev.expected)
                if not isinstance(val, str) or not re.match(pattern, val):
                    violated = True
                    expected_schema = {field: {"type": "string", "pattern": pattern}}
            elif ev.rule == "require_null":
                if val is not None:
                    violated = True
                    expected_schema = {field: {"type": "null"}}

            if violated:
                self.fault_history.append(
                    {
                        "tool": tool_name,
                        "attempt": self.tool_call_counts[tool_name],
                        "fault_type": "schema",
                        "field": field,
                        "received": val,
                    }
                )
                if tool_name == "apply_order_action":
                    self.backend.record_rejected_audit(
                        order_id=str(arguments.get("order_id", "")),
                        action_type=str(arguments.get("action_type", "")),
                        amount=arguments.get("amount") if isinstance(arguments.get("amount"), (int, float)) else None,
                        reason_code=str(arguments.get("reason_code", "")),
                        idempotency_key=arguments.get("idempotency_key"),
                        detail=f"Scheduled schema violation on field '{field}'",
                    )
                raise SimulatedSchemaError(
                    raw_message=f"Error 400: Bad Request - invalid parameter in {tool_name}",
                    invalid_fields=[field],
                    expected_schema=expected_schema,
                    hint=hint,
                )

    def _should_trigger_post_commit_timeout(self, valid_commit_num: int) -> bool:
        for ev in self.fault_schedule:
            if (
                ev.type == "post_commit_timeout"
                and ev.tool == "apply_order_action"
                and valid_commit_num in ev.on_calls
            ):
                return True
        return False

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool call through the fault-injection proxy."""
        if tool_name not in self.tool_call_counts:
            raise SimulatedSchemaError(
                raw_message=f"Error 400: Unknown tool '{tool_name}'",
                invalid_fields=["tool_name"],
                expected_schema={"tool_name": {"enum": list(self.tool_call_counts.keys())}},
                hint="Use one of lookup_order, check_policy, apply_order_action.",
            )

        self.tool_call_counts[tool_name] += 1
        attempt_num = self.tool_call_counts[tool_name]

        # 1. Transient fault check (before any backend execution).
        self._check_transient(tool_name, attempt_num)

        # 2. Scheduled strict schema contract check.
        self._check_scheduled_schema(tool_name, arguments)

        # 3. Execute underlying backend tool.
        try:
            if tool_name == "lookup_order":
                return self.backend.lookup_order(order_id=arguments.get("order_id", ""))
            if tool_name == "check_policy":
                return self.backend.check_policy(
                    order_id=arguments.get("order_id", ""),
                    action_type=arguments.get("action_type", ""),
                )
            if tool_name == "apply_order_action":
                result = self.backend.apply_order_action(
                    order_id=arguments.get("order_id", ""),
                    action_type=arguments.get("action_type", ""),
                    amount=arguments.get("amount"),
                    reason_code=arguments.get("reason_code", ""),
                    idempotency_key=arguments.get("idempotency_key"),
                )
                if not result.get("idempotent_replay", False):
                    self.valid_write_commits += 1
                    if self._should_trigger_post_commit_timeout(self.valid_write_commits):
                        self.fault_history.append(
                            {
                                "tool": tool_name,
                                "attempt": attempt_num,
                                "valid_commit_num": self.valid_write_commits,
                                "fault_type": "post_commit_timeout",
                            }
                        )
                        raise SimulatedPostCommitTimeoutError(
                            tool=tool_name,
                            committed_result=result,
                        )
                return result
        except BackendSchemaError as exc:
            self.fault_history.append(
                {
                    "tool": tool_name,
                    "attempt": attempt_num,
                    "fault_type": "schema",
                    "fields": exc.invalid_fields,
                }
            )
            raise SimulatedSchemaError(
                raw_message=f"Error 400: Bad Request - invalid parameter in {tool_name}",
                invalid_fields=exc.invalid_fields,
                expected_schema=exc.expected_schema,
                hint=exc.hint,
            ) from exc

        raise AssertionError(f"Unreachable tool_name: {tool_name}")
