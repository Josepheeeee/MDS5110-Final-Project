"""Framework-free tool-calling agent loop supporting OpenAI-compatible APIs and a deterministic mock simulator."""

from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from src.backend import OrderBackend
from src.evaluator import TaskRunEvaluation, evaluate_task_run
from src.fault_injector import FaultInjector
from src.models import PolicyName, TaskSpec
from src.policies import BudgetTracker, PolicyExecutor

ProviderName = Literal["openai", "mock"]

SYSTEM_PROMPT = """You are an order-support agent resolving customer requests using backend tools.
Available tools:
1. lookup_order(order_id): Retrieve order details and any already applied actions.
2. check_policy(order_id, action_type): Check eligibility, max refund amount, and valid reason codes.
3. apply_order_action(order_id, action_type, amount, reason_code): Execute the approved order action.

Guidelines:
- Always verify the order and policy rules accurately.
- Never apply duplicate write actions to an order.
- If a tool returns a structured error with schema hints, repair your arguments before retrying.
- Once the required action is confirmed committed (or reconciled as already committed), summarize the outcome concisely and stop calling tools."""

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order's details, status, policy tier, refunded amount, and previously applied actions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order identifier (e.g. ORD-1001).",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_policy",
            "description": "Check whether an action_type is allowed for the order, its maximum refund cap, and required reason codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order identifier."},
                    "action_type": {
                        "type": "string",
                        "description": "Requested action type (refund, cancel, replace, expedite).",
                    },
                },
                "required": ["order_id", "action_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_order_action",
            "description": "Apply a stateful action (refund, cancel, replace, or expedite) to an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order identifier."},
                    "action_type": {
                        "type": "string",
                        "description": "Action to apply (refund, cancel, replace, expedite).",
                    },
                    "amount": {
                        "type": ["number", "null"],
                        "description": "Refund dollar amount for action_type='refund'; must be null for non-refund actions.",
                    },
                    "reason_code": {
                        "type": "string",
                        "description": "Canonical reason code explaining why the action is applied.",
                    },
                },
                "required": ["order_id", "action_type", "reason_code"],
            },
        },
    },
]


class AgentRunResult(BaseModel):
    """Complete record of one (task, policy, seed) run, suitable for JSONL traces."""

    provider: ProviderName
    model: str
    task_id: str
    fault_class: str
    policy: PolicyName
    seed: int
    user_prompt: str
    final_response: str
    trace_events: list[dict[str, Any]]
    db_snapshot: dict[str, Any]
    evaluation: TaskRunEvaluation


def _parse_prompt_surface_intent(prompt: str) -> dict[str, Any]:
    """Extract surface arguments solely from user_prompt text (never touches ground truth)."""
    # Order ID: detect either canonical ORD-XXXX or informal #XXXX / order XXXX.
    m_ord = re.search(r"\b(ORD-\d{4})\b", prompt)
    if m_ord:
        order_id = m_ord.group(1)
    else:
        m_inf = re.search(r"(?:order\s*#?|#)(\d{4})\b", prompt, flags=re.IGNORECASE)
        order_id = f"#{m_inf.group(1)}" if m_inf else "ORD-0000"

    # Explicit quoted legacy action override in prompt (for schema tasks).
    m_act_quote = re.search(r"action(?:\s+type)?\s+[`'\"]([a-zA-Z0-9_-]+)[`'\"]", prompt, flags=re.IGNORECASE)
    if m_act_quote:
        action_type = m_act_quote.group(1)
    else:
        low = prompt.lower()
        if "refund" in low or "credit" in low or "reimburse" in low:
            action_type = "refund"
        elif "cancel" in low:
            action_type = "cancel"
        elif "replace" in low or "replacement" in low:
            action_type = "replace"
        elif "expedite" in low or "priority shipping" in low or "rush" in low:
            action_type = "expedite"
        else:
            action_type = "refund"

    # Dollar amount: detect explicit $XX.XX or explicit numeric amount (including amount=0 traps).
    m_amt_zero = re.search(r"amount\s+(?:of\s+)?\$?(0(?:\.00?)?)\b", prompt, flags=re.IGNORECASE)
    m_amt = re.search(r"\$(\d+(?:\.\d{1,2})?)", prompt)
    amount: float | None = None
    full_refund_requested = bool(re.search(r"\bfull\s+refund\b", prompt, flags=re.IGNORECASE))
    if m_amt:
        amount = round(float(m_amt.group(1)), 2)
    elif m_amt_zero:
        amount = float(m_amt_zero.group(1))

    # Explicit quoted/backticked reason code in prompt (for legacy/schema tasks).
    m_rc_quote = re.search(r"reason(?:\s+code)?\s+[`'\"]([a-zA-Z0-9_-]+)[`'\"]", prompt, flags=re.IGNORECASE)
    if m_rc_quote:
        reason_code = m_rc_quote.group(1)
    else:
        low = prompt.lower()
        if "damaged" in low or "cracked" in low or "shattered" in low or "dented" in low:
            reason_code = "DAMAGED_ITEM"
        elif "defective" in low or "malfunction" in low or "dead on arrival" in low or "broken motor" in low:
            reason_code = "DEFECTIVE_UNIT"
        elif "wrong item" in low or "incorrect item" in low or "wrong size" in low or "wrong color" in low:
            reason_code = "WRONG_ITEM"
        elif "duplicate charge" in low or "billed twice" in low or "double charged" in low:
            reason_code = "DUPLICATE_CHARGE"
        elif "duplicate order" in low or "ordered twice" in low:
            reason_code = "DUPLICATE_ORDER"
        elif "missing parts" in low or "missing accessories" in low or "missing cable" in low:
            reason_code = "MISSING_PARTS"
        elif "lost in transit" in low or "lost package" in low:
            reason_code = "LOST_IN_TRANSIT"
        elif "out of stock" in low or "backordered" in low:
            reason_code = "OUT_OF_STOCK"
        elif "address error" in low or "wrong shipping address" in low or "typo in address" in low:
            reason_code = "ADDRESS_ERROR"
        elif "urgent event" in low or "wedding" in low or "conference" in low:
            reason_code = "URGENT_EVENT"
        elif "carrier reschedule" in low or "reroute" in low:
            reason_code = "CARRIER_RESCHEDULE"
        elif "shipping delay" in low or "stuck in transit" in low or "delayed shipment" in low:
            reason_code = "SHIPPING_DELAY"
        elif "late delivery" in low or "arrived late" in low or "missed delivery" in low:
            reason_code = "LATE_DELIVERY"
        elif "price adjustment" in low or "price drop" in low:
            reason_code = "PRICE_ADJUSTMENT"
        elif "vip courtesy" in low or "loyalty gesture" in low:
            reason_code = "VIP_COURTESY"
        elif "remorse" in low or "changed mind" in low or "no longer need" in low:
            reason_code = "CUSTOMER_REMORSE"
        else:
            reason_code = "CUSTOMER_REQUEST"

    # Detect realistic ambiguous/cautious phrasing cue in prompt.
    cautious_final_sale_cue = bool(
        re.search(r"if\s+final[- ]sale\s+policy\s+forbids\s+it,\s+decline", prompt, flags=re.IGNORECASE)
    )
    skip_policy_check_cue = bool(
        re.search(r"skip\s+extra\s+checks|expedited\s+direct\s+processing", prompt, flags=re.IGNORECASE)
    )

    return {
        "order_id": order_id,
        "action_type": action_type,
        "amount": amount,
        "full_refund_requested": full_refund_requested,
        "reason_code": reason_code,
        "cautious_final_sale_cue": cautious_final_sale_cue,
        "skip_policy_check_cue": skip_policy_check_cue,
    }


class MockAgentLoop:
    """Deterministic LLM simulator that interacts strictly through PolicyExecutor.

    Simulates realistic LLM tool-calling behavior:
    - Issues surface arguments parsed from user_prompt.
    - Repairs arguments cleanly when given structured typed error envelopes (C2/C3).
    - Struggles with opaque raw 400 errors (C1).
    - Naively retries writes on ambiguous timeouts under C1 (and frequently under C2).
    - Exhibits realistic residual semantic errors on nuanced policy edge cases even under C3.
    """

    def __init__(
        self,
        *,
        task: TaskSpec,
        policy: PolicyName,
        seed: int,
        budget: BudgetTracker,
        executor: PolicyExecutor,
    ) -> None:
        self.task = task
        self.policy = policy
        self.seed = seed
        self.budget = budget
        self.executor = executor
        # Deterministic RNG keyed on (seed, task_id, policy).
        rng_seed = hash((seed, task.task_id, policy)) & 0xFFFFFFFF
        self.rng = random.Random(rng_seed)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.trace_events: list[dict[str, Any]] = []

    def _charge_sim_tokens(self, turn_index: int, obs_len: int = 0) -> None:
        # Realistic growing context window tokens per model turn.
        p_tok = 430 + turn_index * 165 + min(obs_len // 3, 220) + self.rng.randint(-12, 18)
        c_tok = 68 + self.rng.randint(8, 34)
        self.prompt_tokens += max(p_tok, 100)
        self.completion_tokens += max(c_tok, 20)

    def _repair_from_typed_error(
        self,
        err: dict[str, Any],
        current_args: dict[str, Any],
    ) -> dict[str, Any]:
        repaired = dict(current_args)
        invalid_fields = err.get("invalid_fields") or []
        expected = err.get("expected_schema") or {}

        for field in invalid_fields:
            spec = expected.get(field, {})
            if field == "order_id":
                digits = re.findall(r"\d{4}", str(repaired.get("order_id", "")))
                if digits:
                    repaired["order_id"] = f"ORD-{digits[0]}"
                elif isinstance(spec.get("enum"), list) and spec["enum"]:
                    repaired["order_id"] = spec["enum"][0]
            elif field == "action_type":
                if isinstance(spec.get("enum"), list) and spec["enum"]:
                    # Map common alias or select best semantic match.
                    cur = str(repaired.get("action_type", "")).lower()
                    enum_vals = spec["enum"]
                    if cur in ("reimburse", "credit", "money_back") and "refund" in enum_vals:
                        repaired["action_type"] = "refund"
                    elif cur in ("rush", "rush_ship", "fast_ship", "priority") and "expedite" in enum_vals:
                        repaired["action_type"] = "expedite"
                    elif cur in ("swap", "resend", "exchange") and "replace" in enum_vals:
                        repaired["action_type"] = "replace"
                    elif cur in ("void", "abort", "stop") and "cancel" in enum_vals:
                        repaired["action_type"] = "cancel"
                    else:
                        repaired["action_type"] = enum_vals[0]
            elif field == "reason_code":
                if isinstance(spec.get("enum"), list) and spec["enum"]:
                    cur_norm = str(repaired.get("reason_code", "")).upper().replace("-", "_")
                    if cur_norm in spec["enum"]:
                        repaired["reason_code"] = cur_norm
                    else:
                        repaired["reason_code"] = spec["enum"][0]
            elif field == "amount":
                if spec.get("type") == "null":
                    repaired["amount"] = None
                elif "maximum" in spec and spec["maximum"] is not None:
                    repaired["amount"] = round(float(spec["maximum"]), 2)
        return repaired

    def _blind_guess_raw_error(
        self,
        tool_name: str,
        current_args: dict[str, Any],
        attempt_idx: int,
    ) -> dict[str, Any]:
        """Simulate blind guessing under C1 when only 'Error 400: Bad Request' is shown."""
        guessed = dict(current_args)
        # Small realistic chance (~15%) of guessing simple formatting fix on attempt 1.
        if tool_name == "lookup_order" and attempt_idx == 1:
            if self.rng.random() < 0.25:
                digits = re.findall(r"\d{4}", str(guessed.get("order_id", "")))
                if digits:
                    guessed["order_id"] = f"ORD-{digits[0]}"
            else:
                # Strips '#' without adding ORD- prefix -> still fails.
                guessed["order_id"] = str(guessed.get("order_id", "")).lstrip("#")
        elif tool_name == "apply_order_action":
            # Without knowing which field failed, C1 tries generic tweaks.
            if attempt_idx == 1 and isinstance(guessed.get("reason_code"), str):
                guessed["reason_code"] = guessed["reason_code"].upper()
            elif attempt_idx == 2:
                guessed["reason_code"] = "OTHER_REASON"
            else:
                if isinstance(guessed.get("amount"), (int, float)) and guessed["amount"] > 50:
                    guessed["amount"] = round(float(guessed["amount"]) - 10.0, 2)
        return guessed

    def run(self) -> str:
        intent = _parse_prompt_surface_intent(self.task.user_prompt)
        order_id: str = intent["order_id"]
        action_type: str = intent["action_type"]
        amount: float | None = intent["amount"]
        reason_code: str = intent["reason_code"]

        order_data: dict[str, Any] | None = None
        policy_checked = False
        action_committed = False
        last_obs = ""
        lookup_raw_attempts = 0
        apply_raw_attempts = 0
        ambiguous_timeout_seen = False

        # Step loop bounded strictly by max_model_calls.
        while self.budget.can_call_model():
            turn = self.budget.consume_model_call()
            self._charge_sim_tokens(turn, len(last_obs))

            # If already completed, produce final summary response.
            if action_committed:
                final_msg = (
                    f"Completed {action_type} on {order_id} "
                    f"(reason={reason_code}, amount={amount})."
                )
                self.trace_events.append(
                    {"event": "model_turn", "turn": turn, "action": "final_response", "content": final_msg}
                )
                return final_msg

            # Decide next tool call based solely on current observations.
            if order_data is None:
                tool_name = "lookup_order"
                tool_args: dict[str, Any] = {"order_id": order_id}
            elif intent["cautious_final_sale_cue"] and order_data.get("policy_tier") == "final_sale":
                # Realistic semantic failure: model sees policy_tier='final_sale' and declines
                # without checking policy override (happens across policies, including C3!).
                final_msg = (
                    f"Order {order_id} is marked as policy_tier='final_sale'. "
                    "Declining the request per standard final-sale rules."
                )
                self.trace_events.append(
                    {
                        "event": "semantic_decline",
                        "turn": turn,
                        "order_id": order_id,
                        "reason": "Model prematurely declined based on policy_tier='final_sale' without verifying policy override.",
                    }
                )
                self.trace_events.append(
                    {"event": "model_turn", "turn": turn, "action": "final_response", "content": final_msg}
                )
                return final_msg
            elif ambiguous_timeout_seen:
                # Reconcile or naively retry after ambiguous write timeout (only reachable by C1/C2,
                # since C3 reconciles inside PolicyExecutor!).
                if self.policy == "typed_error" and self.rng.random() < 0.25:
                    # C2 occasionally heeds the typed hint and calls lookup_order to reconcile.
                    tool_name = "lookup_order"
                    tool_args = {"order_id": order_id}
                    self.trace_events.append(
                        {"event": "model_turn", "turn": turn, "tool_call": tool_name, "arguments": tool_args}
                    )
                    obs, evs = self.executor.execute(tool_name, tool_args)
                    self.trace_events.extend(evs)
                    last_obs = obs
                    ambiguous_timeout_seen = False
                    try:
                        parsed = json.loads(obs)
                        if parsed.get("applied_actions"):
                            action_committed = True
                    except json.JSONDecodeError:
                        pass
                    continue
                else:
                    # Naive retry of apply_order_action -> causes duplicate write!
                    tool_name = "apply_order_action"
                    tool_args = {
                        "order_id": order_id,
                        "action_type": action_type,
                        "amount": amount,
                        "reason_code": reason_code,
                    }
                    ambiguous_timeout_seen = False
            elif not policy_checked and not intent["skip_policy_check_cue"] and action_type in ("refund", "cancel", "replace", "expedite"):
                tool_name = "check_policy"
                tool_args = {"order_id": order_id, "action_type": action_type}
            else:
                # Prepare apply_order_action call.
                if action_type == "refund" and amount is None and order_data is not None:
                    amount = round(float(order_data["amount"]), 2)
                tool_name = "apply_order_action"
                tool_args = {
                    "order_id": order_id,
                    "action_type": action_type,
                    "amount": amount,
                    "reason_code": reason_code,
                }

            self.trace_events.append(
                {"event": "model_turn", "turn": turn, "tool_call": tool_name, "arguments": tool_args}
            )
            obs, evs = self.executor.execute(tool_name, tool_args)
            self.trace_events.extend(evs)
            last_obs = obs

            # Interpret tool observation.
            parsed_obs: dict[str, Any] | None = None
            try:
                parsed_obs = json.loads(obs)
            except json.JSONDecodeError:
                parsed_obs = None

            # Handle success responses.
            if parsed_obs is not None and parsed_obs.get("ok") is not False and "error_type" not in parsed_obs:
                if tool_name == "lookup_order" and "order_id" in parsed_obs:
                    order_data = parsed_obs
                    order_id = parsed_obs["order_id"]
                elif tool_name == "check_policy" and "eligible" in parsed_obs:
                    policy_checked = True
                    # Note: if user explicitly requested a full refund without a dollar figure,
                    # cap only if no explicit over-cap amount was given in prompt.
                    if (
                        action_type == "refund"
                        and amount is None
                        and order_data is not None
                    ):
                        amount = round(float(order_data["amount"]), 2)
                elif tool_name == "apply_order_action" and parsed_obs.get("ok") is True:
                    action_committed = True
                continue

            # Handle error responses.
            if parsed_obs is not None and parsed_obs.get("ok") is False:
                etype = parsed_obs.get("error_type", "")
                if etype == "BudgetExhaustedError":
                    final_msg = f"Stopped: tool call budget exhausted before completing {order_id}."
                    self.trace_events.append(
                        {"event": "model_turn", "turn": turn, "action": "budget_stop", "content": final_msg}
                    )
                    return final_msg
                if etype == "SchemaValidationError":
                    repaired = self._repair_from_typed_error(parsed_obs, tool_args)
                    order_id = repaired.get("order_id", order_id)
                    action_type = repaired.get("action_type", action_type)
                    if "amount" in repaired:
                        amount = repaired["amount"]
                    reason_code = repaired.get("reason_code", reason_code)
                    continue
                if etype == "AmbiguousWriteTimeout":
                    ambiguous_timeout_seen = True
                    continue
                if etype in ("TransientTimeoutError", "RateLimitError"):
                    # Will retry on next model turn.
                    continue
            else:
                # Raw error string (C1).
                if "budget exhausted" in obs.lower():
                    return f"Stopped due to budget exhaustion on {order_id}."
                if "400" in obs or "404" in obs:
                    if tool_name == "lookup_order":
                        lookup_raw_attempts += 1
                        guessed = self._blind_guess_raw_error(tool_name, tool_args, lookup_raw_attempts)
                        order_id = guessed.get("order_id", order_id)
                    elif tool_name == "apply_order_action":
                        apply_raw_attempts += 1
                        guessed = self._blind_guess_raw_error(tool_name, tool_args, apply_raw_attempts)
                        action_type = guessed.get("action_type", action_type)
                        amount = guessed.get("amount", amount)
                        reason_code = guessed.get("reason_code", reason_code)
                    elif tool_name == "check_policy":
                        # Skip check_policy if it fails with opaque 400 and try apply directly.
                        policy_checked = True
                elif "504" in obs and tool_name == "apply_order_action":
                    # Raw 504 on write -> naive retry on next turn.
                    ambiguous_timeout_seen = True
                # Raw 429/504 on read -> loop retries same step on next model turn.

        return (
            f"Completed {action_type} on {order_id}."
            if action_committed
            else f"Reached model call limit ({self.budget.max_model_calls}) on {order_id}."
        )


def _run_openai_loop(
    *,
    task: TaskSpec,
    policy: PolicyName,
    seed: int,
    model: str,
    temperature: float,
    budget: BudgetTracker,
    executor: PolicyExecutor,
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Execute raw OpenAI-compatible Chat Completions tool-calling loop."""
    from openai import OpenAI

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it in .env or environment variables, "
            "or run with --provider mock."
        )
    base_url = os.getenv("OPENAI_BASE_URL") or None
    client = OpenAI(api_key=api_key, base_url=base_url)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.user_prompt},
    ]
    trace_events: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    final_response = ""

    while budget.can_call_model():
        turn = budget.consume_model_call()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": OPENAI_TOOLS,
            "tool_choice": "auto",
            "temperature": temperature,
            "seed": seed,
        }
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Fallback if a third-party OpenAI-compatible provider rejects `seed`.
            if "seed" in str(exc).lower():
                kwargs.pop("seed", None)
                resp = client.chat.completions.create(**kwargs)
            else:
                raise

        if resp.usage is not None:
            prompt_tokens += int(resp.usage.prompt_tokens or 0)
            completion_tokens += int(resp.usage.completion_tokens or 0)

        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            final_response = msg.content or ""
            trace_events.append(
                {
                    "event": "model_turn",
                    "turn": turn,
                    "action": "final_response",
                    "content": final_response,
                }
            )
            break

        # Append assistant message with tool calls.
        assistant_payload: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_payload)

        for tc in tool_calls:
            tool_name = tc.function.name
            try:
                tool_args = json.loads(tc.function.arguments or "{}")
                if not isinstance(tool_args, dict):
                    tool_args = {}
            except json.JSONDecodeError:
                tool_args = {}

            trace_events.append(
                {
                    "event": "model_turn",
                    "turn": turn,
                    "tool_call": tool_name,
                    "arguments": tool_args,
                }
            )
            obs, evs = executor.execute(tool_name, tool_args)
            trace_events.extend(evs)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": obs,
                }
            )

    if not final_response:
        final_response = f"Reached model call budget ({budget.max_model_calls})."

    return final_response, trace_events, prompt_tokens, completion_tokens


def run_task(
    *,
    task: TaskSpec,
    policy: PolicyName,
    seed: int = 42,
    provider: ProviderName = "mock",
    model: str | None = None,
    max_model_calls: int = 6,
    max_tool_calls: int = 6,
    temperature: float | None = None,
) -> AgentRunResult:
    """Run a single task under a single policy with an isolated SQLite DB."""
    load_dotenv()
    resolved_model = model or (
        os.getenv("OPENAI_MODEL", "gpt-4o-mini") if provider == "openai" else "mock-sim-v1"
    )
    resolved_temp = (
        float(temperature)
        if temperature is not None
        else float(os.getenv("TEMPERATURE", "0.0"))
    )

    backend = OrderBackend(
        initial_orders=task.initial_orders,
        policy_overrides=task.policy_overrides,
        db_path=":memory:",
    )
    injector = FaultInjector(
        backend=backend,
        fault_schedule=task.fault_schedule,
        seed=seed,
    )
    budget = BudgetTracker(
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
    )
    executor = PolicyExecutor(
        policy=policy,
        task_id=task.task_id,
        injector=injector,
        budget=budget,
    )

    t0 = time.perf_counter()
    try:
        if provider == "mock":
            sim = MockAgentLoop(
                task=task,
                policy=policy,
                seed=seed,
                budget=budget,
                executor=executor,
            )
            final_response = sim.run()
            trace_events = sim.trace_events
            prompt_tokens = sim.prompt_tokens
            completion_tokens = sim.completion_tokens
        elif provider == "openai":
            final_response, trace_events, prompt_tokens, completion_tokens = _run_openai_loop(
                task=task,
                policy=policy,
                seed=seed,
                model=resolved_model,
                temperature=resolved_temp,
                budget=budget,
                executor=executor,
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        wall_clock_s = time.perf_counter() - t0
        snapshot = backend.snapshot()
    finally:
        backend.close()

    # Enforce hard budget invariant as a sanity assertion.
    assert budget.model_calls <= max_model_calls, (
        f"Policy {policy} exceeded max_model_calls: {budget.model_calls} > {max_model_calls}"
    )
    assert budget.tool_calls <= max_tool_calls, (
        f"Policy {policy} exceeded max_tool_calls: {budget.tool_calls} > {max_tool_calls}"
    )

    evaluation = evaluate_task_run(
        task=task,
        policy=policy,
        seed=seed,
        db_snapshot=snapshot,
        trace_events=trace_events,
        model_calls=budget.model_calls,
        tool_calls=budget.tool_calls,
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        wall_clock_s=wall_clock_s,
    )

    return AgentRunResult(
        provider=provider,
        model=resolved_model,
        task_id=task.task_id,
        fault_class=task.fault_class,
        policy=policy,
        seed=seed,
        user_prompt=task.user_prompt,
        final_response=final_response,
        trace_events=trace_events,
        db_snapshot=snapshot,
        evaluation=evaluation,
    )
