"""Matched-budget recovery policies (C1, C2, C3) for tool execution."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from src.fault_injector import (
    FaultInjector,
    InjectedFaultError,
    SimulatedPostCommitTimeoutError,
    SimulatedSchemaError,
    SimulatedTransientError,
)
from src.models import PolicyName

ALL_POLICIES: tuple[PolicyName, ...] = (
    "plain_retry",
    "typed_error",
    "bounded_repair_idempotent",
)

POLICY_LABELS: dict[PolicyName, str] = {
    "plain_retry": "C1: Plain Retry",
    "typed_error": "C2: Typed Error",
    "bounded_repair_idempotent": "C3: Bounded Repair + Idempotent",
}

POLICY_SHORT_LABELS: dict[PolicyName, str] = {
    "plain_retry": "C1 (Plain Retry)",
    "typed_error": "C2 (Typed Error)",
    "bounded_repair_idempotent": "C3 (Bounded+Idem)",
}


class BudgetExhaustedError(RuntimeError):
    """Raised when a policy attempts to exceed its matched model or tool budget."""

    def __init__(self, resource: str, limit: int) -> None:
        super().__init__(f"Budget exhausted: {resource} reached limit {limit}")
        self.resource = resource
        self.limit = limit


@dataclass
class BudgetTracker:
    """Strictly enforces matched model-call and tool-call caps across all policies."""

    max_model_calls: int = 6
    max_tool_calls: int = 6
    model_calls: int = 0
    tool_calls: int = 0

    def can_call_model(self) -> bool:
        return self.model_calls < self.max_model_calls

    def can_call_tool(self) -> bool:
        return self.tool_calls < self.max_tool_calls

    def consume_model_call(self) -> int:
        if not self.can_call_model():
            raise BudgetExhaustedError("model_calls", self.max_model_calls)
        self.model_calls += 1
        return self.model_calls

    def consume_tool_call(self) -> int:
        if not self.can_call_tool():
            raise BudgetExhaustedError("tool_calls", self.max_tool_calls)
        self.tool_calls += 1
        return self.tool_calls


def make_idempotency_key(task_id: str, arguments: dict[str, Any]) -> str:
    """Create a deterministic idempotency key for a write tool invocation."""
    order_id = str(arguments.get("order_id", "")).strip()
    action_type = str(arguments.get("action_type", "")).strip()
    raw_amount = arguments.get("amount")
    if isinstance(raw_amount, (int, float)) and not isinstance(raw_amount, bool):
        norm_amount = f"{round(float(raw_amount), 2):.2f}"
    else:
        norm_amount = "none"
    reason_code = str(arguments.get("reason_code", "")).strip()
    canonical = f"{task_id}|{order_id}|{action_type}|{norm_amount}|{reason_code}"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"idem-{task_id}-{digest}"


class PolicyExecutor:
    """Executes tool calls according to one of the 3 matched-budget recovery policies."""

    def __init__(
        self,
        *,
        policy: PolicyName,
        task_id: str,
        injector: FaultInjector,
        budget: BudgetTracker,
        max_transient_retries: int = 2,
    ) -> None:
        self.policy = policy
        self.task_id = task_id
        self.injector = injector
        self.budget = budget
        self.max_transient_retries = max_transient_retries

    def _budget_error_payload(self, tool_name: str) -> str:
        if self.policy == "plain_retry":
            return f"Error: Tool call budget exhausted ({self.budget.max_tool_calls} max calls)."
        return json.dumps(
            {
                "ok": False,
                "error_type": "BudgetExhaustedError",
                "retryable": False,
                "tool": tool_name,
                "tool_calls_used": self.budget.tool_calls,
                "max_tool_calls": self.budget.max_tool_calls,
                "hint": "Tool call budget reached. Summarize current state without further tool calls.",
            },
            ensure_ascii=True,
        )

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Execute a single model-requested tool call under the active policy.

        Returns:
            (observation_for_model, trace_events)
        """
        if self.policy == "plain_retry":
            return self._execute_c1_or_c2(tool_name, arguments, error_mode="raw")
        if self.policy == "typed_error":
            return self._execute_c1_or_c2(tool_name, arguments, error_mode="typed")
        if self.policy == "bounded_repair_idempotent":
            return self._execute_c3(tool_name, arguments)
        raise ValueError(f"Unknown policy: {self.policy}")

    def _execute_c1_or_c2(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        error_mode: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []
        args = dict(arguments)
        # Neither C1 nor C2 injects deterministic idempotency keys.
        args.pop("idempotency_key", None)

        if not self.budget.can_call_tool():
            obs = self._budget_error_payload(tool_name)
            events.append(
                {
                    "event": "tool_budget_exhausted",
                    "tool": tool_name,
                    "arguments": args,
                    "tool_calls_used": self.budget.tool_calls,
                }
            )
            return obs, events

        call_num = self.budget.consume_tool_call()
        try:
            result = self.injector.call_tool(tool_name, args)
            obs = json.dumps(result, ensure_ascii=True)
            events.append(
                {
                    "event": "tool_call",
                    "tool": tool_name,
                    "arguments": args,
                    "tool_call_index": call_num,
                    "ok": True,
                    "result": result,
                }
            )
            return obs, events
        except InjectedFaultError as exc:
            obs = exc.format_for_policy("raw" if error_mode == "raw" else "typed")
            events.append(
                {
                    "event": "tool_call",
                    "tool": tool_name,
                    "arguments": args,
                    "tool_call_index": call_num,
                    "ok": False,
                    "error_type": exc.error_type,
                    "observation": obs,
                }
            )
            return obs, events

    def _execute_c3(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []
        args = dict(arguments)
        idem_key: str | None = None
        if tool_name == "apply_order_action":
            idem_key = make_idempotency_key(self.task_id, args)
            args["idempotency_key"] = idem_key

        transient_retries = 0
        while True:
            if not self.budget.can_call_tool():
                obs = self._budget_error_payload(tool_name)
                events.append(
                    {
                        "event": "tool_budget_exhausted",
                        "tool": tool_name,
                        "arguments": args,
                        "tool_calls_used": self.budget.tool_calls,
                    }
                )
                return obs, events

            call_num = self.budget.consume_tool_call()
            try:
                result = self.injector.call_tool(tool_name, args)
                obs = json.dumps(result, ensure_ascii=True)
                events.append(
                    {
                        "event": "tool_call",
                        "tool": tool_name,
                        "arguments": args,
                        "tool_call_index": call_num,
                        "auto_retry_attempt": transient_retries,
                        "ok": True,
                        "result": result,
                    }
                )
                return obs, events

            except SimulatedTransientError as exc:
                obs = exc.format_for_policy("typed")
                events.append(
                    {
                        "event": "tool_call",
                        "tool": tool_name,
                        "arguments": args,
                        "tool_call_index": call_num,
                        "auto_retry_attempt": transient_retries,
                        "ok": False,
                        "error_type": exc.error_type,
                        "observation": obs,
                    }
                )
                if transient_retries < self.max_transient_retries and self.budget.can_call_tool():
                    transient_retries += 1
                    events.append(
                        {
                            "event": "policy_auto_retry",
                            "tool": tool_name,
                            "retry_number": transient_retries,
                            "max_transient_retries": self.max_transient_retries,
                        }
                    )
                    continue
                return obs, events

            except SimulatedSchemaError as exc:
                obs = exc.format_for_policy("typed")
                events.append(
                    {
                        "event": "tool_call",
                        "tool": tool_name,
                        "arguments": args,
                        "tool_call_index": call_num,
                        "ok": False,
                        "error_type": exc.error_type,
                        "observation": obs,
                    }
                )
                return obs, events

            except SimulatedPostCommitTimeoutError as exc:
                obs = exc.format_for_policy("typed")
                events.append(
                    {
                        "event": "tool_call",
                        "tool": tool_name,
                        "arguments": args,
                        "tool_call_index": call_num,
                        "ok": False,
                        "error_type": exc.error_type,
                        "observation": obs,
                    }
                )
                return self._reconcile_after_timeout(
                    order_id=str(args.get("order_id", "")),
                    write_args=args,
                    idem_key=idem_key,
                    fallback_obs=obs,
                    events=events,
                )

    def _reconcile_after_timeout(
        self,
        *,
        order_id: str,
        write_args: dict[str, Any],
        idem_key: str | None,
        fallback_obs: str,
        events: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Read-after-timeout reconciliation via lookup_order before any write retry."""
        lookup_result: dict[str, Any] | None = None
        lookup_retries = 0

        while self.budget.can_call_tool():
            call_num = self.budget.consume_tool_call()
            try:
                lookup_result = self.injector.call_tool("lookup_order", {"order_id": order_id})
                events.append(
                    {
                        "event": "reconciliation_lookup",
                        "tool": "lookup_order",
                        "arguments": {"order_id": order_id},
                        "tool_call_index": call_num,
                        "ok": True,
                        "result": lookup_result,
                    }
                )
                break
            except SimulatedTransientError as exc:
                events.append(
                    {
                        "event": "reconciliation_lookup",
                        "tool": "lookup_order",
                        "arguments": {"order_id": order_id},
                        "tool_call_index": call_num,
                        "ok": False,
                        "error_type": exc.error_type,
                    }
                )
                if lookup_retries < self.max_transient_retries and self.budget.can_call_tool():
                    lookup_retries += 1
                    continue
                return fallback_obs, events
            except InjectedFaultError as exc:
                events.append(
                    {
                        "event": "reconciliation_lookup",
                        "tool": "lookup_order",
                        "arguments": {"order_id": order_id},
                        "tool_call_index": call_num,
                        "ok": False,
                        "error_type": exc.error_type,
                    }
                )
                return fallback_obs, events

        if lookup_result is None:
            return fallback_obs, events

        applied_actions = lookup_result.get("applied_actions", [])
        matched = None
        for act in applied_actions:
            if idem_key and act.get("idempotency_key") == idem_key:
                matched = act
                break
            if (
                act.get("action_type") == write_args.get("action_type")
                and act.get("reason_code") == write_args.get("reason_code")
                and act.get("amount") == write_args.get("amount")
            ):
                matched = act
                break

        if matched is not None:
            reconciled = {
                "ok": True,
                "status": "reconciled_after_timeout",
                "reconciled_after_timeout": True,
                "duplicate_prevented": True,
                "action": matched,
                "order": lookup_result,
                "note": (
                    "Ambiguous write timeout reconciled via lookup_order: action was already "
                    "committed with matching idempotency_key. Do not retry apply_order_action."
                ),
            }
            events.append(
                {
                    "event": "reconciliation_resolved",
                    "reconciled": True,
                    "duplicate_prevented": True,
                    "matched_action_id": matched.get("action_id"),
                    "idempotency_key": idem_key,
                }
            )
            return json.dumps(reconciled, ensure_ascii=True), events

        # Write did NOT commit before timeout -> safe to retry once with same idempotency_key.
        if self.budget.can_call_tool():
            call_num = self.budget.consume_tool_call()
            try:
                retry_res = self.injector.call_tool("apply_order_action", write_args)
                events.append(
                    {
                        "event": "idempotent_write_retry",
                        "tool": "apply_order_action",
                        "arguments": write_args,
                        "tool_call_index": call_num,
                        "ok": True,
                        "result": retry_res,
                    }
                )
                return json.dumps(retry_res, ensure_ascii=True), events
            except InjectedFaultError as exc:
                obs = exc.format_for_policy("typed")
                events.append(
                    {
                        "event": "idempotent_write_retry",
                        "tool": "apply_order_action",
                        "arguments": write_args,
                        "tool_call_index": call_num,
                        "ok": False,
                        "error_type": exc.error_type,
                    }
                )
                return obs, events

        return fallback_obs, events
