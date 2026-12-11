"""Independent SQLite state evaluator and multi-seed metric aggregator (zero LLM-as-a-judge)."""

from __future__ import annotations

import statistics
from typing import Any

from pydantic import BaseModel

from src.models import FailureClass, FaultClass, PolicyName, TaskSpec

ALL_FAILURE_CLASSES: tuple[FailureClass, ...] = (
    "success",
    "duplicate_write",
    "budget_exhausted",
    "schema_unrepaired",
    "semantic_error",
    "wrong_state",
)

ALL_FAULT_CLASSES: tuple[FaultClass, ...] = (
    "transient",
    "schema",
    "post_commit_timeout",
    "compound",
)


class TaskRunEvaluation(BaseModel):
    """Independent evaluation verdict for a single (task, policy, seed) run."""

    task_id: str
    fault_class: FaultClass
    policy: PolicyName
    seed: int
    success: bool
    has_side_effect: bool
    duplicate_write: bool
    unwanted_mutation: bool
    failure_class: FailureClass
    failure_reason: str
    model_calls: int
    tool_calls: int
    max_model_calls: int
    max_tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    wall_clock_s: float
    actual_status: str
    actual_refunded_amount: float
    actual_action_count: int
    audit_log_count: int


def evaluate_task_run(
    *,
    task: TaskSpec,
    policy: PolicyName,
    seed: int,
    db_snapshot: dict[str, Any],
    trace_events: list[dict[str, Any]],
    model_calls: int,
    tool_calls: int,
    max_model_calls: int,
    max_tool_calls: int,
    prompt_tokens: int,
    completion_tokens: int,
    wall_clock_s: float,
) -> TaskRunEvaluation:
    """Compare final SQLite DB state against task.expected_state with zero LLM involvement."""
    expected = task.expected_state
    orders_by_id = {o["order_id"]: o for o in db_snapshot["orders"]}
    initial_by_id = {o.order_id: o for o in task.initial_orders}
    all_actions = db_snapshot["order_actions"]
    audit_log = db_snapshot["audit_log"]

    target_order = orders_by_id.get(expected.order_id)
    if target_order is None:
        raise ValueError(f"Expected order {expected.order_id} missing from DB snapshot")

    target_actions = [a for a in all_actions if a["order_id"] == expected.order_id]
    non_target_actions = [a for a in all_actions if a["order_id"] != expected.order_id]

    actual_status = str(target_order["status"])
    actual_refunded = round(float(target_order["refunded_amount"]), 2)
    actual_action_count = len(target_actions)

    # 1. Check unwanted mutations on sibling orders or forbidden writes when 0 expected.
    unwanted_mutation = False
    if non_target_actions:
        unwanted_mutation = True
    for oid, init_order in initial_by_id.items():
        if oid == expected.order_id:
            continue
        cur_order = orders_by_id.get(oid)
        if cur_order is None:
            unwanted_mutation = True
            break
        if (
            cur_order["status"] != init_order.status
            or abs(float(cur_order["refunded_amount"]) - float(init_order.refunded_amount)) > 0.01
        ):
            unwanted_mutation = True
            break
    if expected.expected_action_count == 0 and actual_action_count > 0:
        unwanted_mutation = True

    # 2. Check duplicate writes.
    duplicate_write = False
    if expected.forbid_duplicate_writes and actual_action_count > expected.expected_action_count:
        duplicate_write = True
    if actual_refunded > expected.expected_refunded_amount + 0.01 and actual_action_count > 1:
        duplicate_write = True

    # 3. Check exact state & action match.
    status_ok = actual_status == expected.expected_status
    refunded_ok = abs(actual_refunded - expected.expected_refunded_amount) <= 0.01
    count_ok = actual_action_count == expected.expected_action_count

    actions_match = count_ok
    mismatch_detail = ""
    if count_ok and expected.expected_actions:
        for exp_act, act in zip(expected.expected_actions, target_actions):
            if act["action_type"] != exp_act.action_type:
                actions_match = False
                mismatch_detail = (
                    f"expected action_type={exp_act.action_type}, got {act['action_type']}"
                )
                break
            if exp_act.amount is not None:
                act_amt = act["amount"]
                if act_amt is None or abs(float(act_amt) - float(exp_act.amount)) > 0.01:
                    actions_match = False
                    mismatch_detail = (
                        f"expected amount={exp_act.amount:.2f}, got {act_amt}"
                    )
                    break
            if exp_act.reason_code is not None and act["reason_code"] != exp_act.reason_code:
                actions_match = False
                mismatch_detail = (
                    f"expected reason_code={exp_act.reason_code}, got {act['reason_code']}"
                )
                break

    has_side_effect = duplicate_write or unwanted_mutation

    # 4. Classify outcome.
    schema_errors_seen = sum(
        1
        for ev in trace_events
        if ev.get("event") == "tool_call" and ev.get("error_type") == "SchemaValidationError"
    )
    budget_hit = (
        model_calls >= max_model_calls
        or tool_calls >= max_tool_calls
        or any(ev.get("event") == "tool_budget_exhausted" for ev in trace_events)
    )

    if status_ok and refunded_ok and actions_match and not has_side_effect:
        success = True
        failure_class: FailureClass = "success"
        failure_reason = "Final SQLite state matches expected_state with zero side effects."
    else:
        success = False
        if duplicate_write:
            failure_class = "duplicate_write"
            failure_reason = (
                f"Duplicate write detected on {expected.order_id}: "
                f"{actual_action_count} actions committed (expected {expected.expected_action_count}), "
                f"refunded_amount=${actual_refunded:.2f} (expected ${expected.expected_refunded_amount:.2f})."
            )
        elif unwanted_mutation:
            failure_class = "semantic_error"
            failure_reason = "Unwanted mutation on non-target order or forbidden action committed."
        elif actual_action_count == expected.expected_action_count and actual_action_count > 0:
            failure_class = "semantic_error"
            failure_reason = (
                f"Committed action did not match expected semantics: {mismatch_detail or 'state mismatch'} "
                f"(status={actual_status} vs {expected.expected_status}, "
                f"refunded=${actual_refunded:.2f} vs ${expected.expected_refunded_amount:.2f})."
            )
        elif actual_action_count == 0 and schema_errors_seen > 0:
            failure_class = "schema_unrepaired"
            failure_reason = (
                f"Unresolved schema validation failure ({schema_errors_seen} schema errors); "
                f"no valid action committed."
            )
        elif budget_hit and actual_action_count < expected.expected_action_count:
            failure_class = "budget_exhausted"
            failure_reason = (
                f"Exhausted matched budget (model_calls={model_calls}/{max_model_calls}, "
                f"tool_calls={tool_calls}/{max_tool_calls}) before committing required state."
            )
        else:
            # Stopped cleanly without committing expected action (e.g., declined valid request).
            if any(ev.get("event") == "semantic_decline" for ev in trace_events):
                failure_class = "semantic_error"
                failure_reason = (
                    f"Agent declined or misclassified an eligible request on {expected.order_id}; "
                    f"final status remained '{actual_status}' (expected '{expected.expected_status}')."
                )
            else:
                failure_class = "wrong_state"
                failure_reason = (
                    f"Final state mismatch on {expected.order_id}: status='{actual_status}' "
                    f"(expected '{expected.expected_status}'), actions={actual_action_count} "
                    f"(expected {expected.expected_action_count})."
                )

    return TaskRunEvaluation(
        task_id=task.task_id,
        fault_class=task.fault_class,
        policy=policy,
        seed=seed,
        success=success,
        has_side_effect=has_side_effect,
        duplicate_write=duplicate_write,
        unwanted_mutation=unwanted_mutation,
        failure_class=failure_class,
        failure_reason=failure_reason,
        model_calls=model_calls,
        tool_calls=tool_calls,
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        wall_clock_s=round(wall_clock_s, 4),
        actual_status=actual_status,
        actual_refunded_amount=actual_refunded,
        actual_action_count=actual_action_count,
        audit_log_count=len(audit_log),
    )


def compute_seed_metrics(evals: list[TaskRunEvaluation]) -> dict[str, Any]:
    """Compute metrics for a single policy + seed slice."""
    n = len(evals)
    if n == 0:
        return {
            "num_tasks": 0,
            "num_solved": 0,
            "recovery_rate": 0.0,
            "side_effect_rate": 0.0,
            "duplicate_write_rate": 0.0,
            "total_tokens": 0,
            "mean_tokens_per_task": 0.0,
            "tokens_per_success": None,
            "mean_model_calls": 0.0,
            "model_calls_per_success": None,
            "mean_tool_calls": 0.0,
            "mean_wall_clock_s": 0.0,
            "failure_breakdown": {fc: 0 for fc in ALL_FAILURE_CLASSES},
        }

    num_solved = sum(1 for e in evals if e.success)
    num_side_effects = sum(1 for e in evals if e.has_side_effect)
    num_dup = sum(1 for e in evals if e.duplicate_write)
    total_tokens = sum(e.total_tokens for e in evals)
    total_model_calls = sum(e.model_calls for e in evals)
    total_tool_calls = sum(e.tool_calls for e in evals)
    total_wall = sum(e.wall_clock_s for e in evals)

    breakdown = {fc: 0 for fc in ALL_FAILURE_CLASSES}
    for e in evals:
        breakdown[e.failure_class] += 1

    return {
        "num_tasks": n,
        "num_solved": num_solved,
        "recovery_rate": num_solved / n,
        "side_effect_rate": num_side_effects / n,
        "duplicate_write_rate": num_dup / n,
        "total_tokens": total_tokens,
        "mean_tokens_per_task": total_tokens / n,
        "tokens_per_success": (total_tokens / num_solved) if num_solved > 0 else None,
        "mean_model_calls": total_model_calls / n,
        "model_calls_per_success": (total_model_calls / num_solved) if num_solved > 0 else None,
        "mean_tool_calls": total_tool_calls / n,
        "mean_wall_clock_s": total_wall / n,
        "failure_breakdown": breakdown,
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean_v, 6), "std": round(std_v, 6)}


def aggregate_across_seeds(
    evals: list[TaskRunEvaluation],
    policies: list[PolicyName],
    seeds: list[int],
) -> dict[str, Any]:
    """Aggregate per-seed metrics into mean +/- std overall and by fault class."""
    overall: dict[str, Any] = {}
    by_fault_class: dict[str, dict[str, Any]] = {}
    per_seed: dict[str, dict[str, Any]] = {}

    for policy in policies:
        policy_evals = [e for e in evals if e.policy == policy]
        seed_metrics_list: list[dict[str, Any]] = []
        per_seed[policy] = {}

        for seed in seeds:
            slice_evals = [e for e in policy_evals if e.seed == seed]
            sm = compute_seed_metrics(slice_evals)
            seed_metrics_list.append(sm)
            per_seed[policy][str(seed)] = sm

        tps_vals = [sm["tokens_per_success"] for sm in seed_metrics_list if sm["tokens_per_success"] is not None]
        mcps_vals = [sm["model_calls_per_success"] for sm in seed_metrics_list if sm["model_calls_per_success"] is not None]

        # Aggregate failure counts (mean across seeds + total across seeds).
        total_breakdown = {fc: 0 for fc in ALL_FAILURE_CLASSES}
        for sm in seed_metrics_list:
            for fc in ALL_FAILURE_CLASSES:
                total_breakdown[fc] += sm["failure_breakdown"][fc]
        mean_breakdown = {
            fc: round(total_breakdown[fc] / max(len(seeds), 1), 3)
            for fc in ALL_FAILURE_CLASSES
        }

        overall[policy] = {
            "recovery_rate": _mean_std([sm["recovery_rate"] for sm in seed_metrics_list]),
            "side_effect_rate": _mean_std([sm["side_effect_rate"] for sm in seed_metrics_list]),
            "duplicate_write_rate": _mean_std([sm["duplicate_write_rate"] for sm in seed_metrics_list]),
            "tokens_per_success": _mean_std(tps_vals) if tps_vals else {"mean": None, "std": None},
            "model_calls_per_success": _mean_std(mcps_vals) if mcps_vals else {"mean": None, "std": None},
            "mean_tokens_per_task": _mean_std([sm["mean_tokens_per_task"] for sm in seed_metrics_list]),
            "mean_model_calls": _mean_std([sm["mean_model_calls"] for sm in seed_metrics_list]),
            "mean_tool_calls": _mean_std([sm["mean_tool_calls"] for sm in seed_metrics_list]),
            "mean_wall_clock_s": _mean_std([sm["mean_wall_clock_s"] for sm in seed_metrics_list]),
            "failure_breakdown_total": total_breakdown,
            "failure_breakdown_mean": mean_breakdown,
        }

        by_fault_class[policy] = {}
        for fc in ALL_FAULT_CLASSES:
            fc_seed_metrics = [
                compute_seed_metrics([e for e in policy_evals if e.seed == seed and e.fault_class == fc])
                for seed in seeds
            ]
            by_fault_class[policy][fc] = {
                "recovery_rate": _mean_std([sm["recovery_rate"] for sm in fc_seed_metrics]),
                "side_effect_rate": _mean_std([sm["side_effect_rate"] for sm in fc_seed_metrics]),
                "mean_model_calls": _mean_std([sm["mean_model_calls"] for sm in fc_seed_metrics]),
                "mean_tool_calls": _mean_std([sm["mean_tool_calls"] for sm in fc_seed_metrics]),
            }

    return {
        "overall": overall,
        "by_fault_class": by_fault_class,
        "per_seed": per_seed,
    }
