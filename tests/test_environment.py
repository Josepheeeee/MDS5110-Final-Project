"""Comprehensive unit and integration tests for the recovery benchmark environment."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent import run_task
from src.backend import BackendSchemaError, OrderBackend
from src.evaluator import evaluate_task_run
from src.fault_injector import (
    FaultInjector,
    SimulatedPostCommitTimeoutError,
    SimulatedSchemaError,
    SimulatedTransientError,
)
from src.models import (
    ExpectedAction,
    ExpectedState,
    FaultEvent,
    InitialOrder,
    PolicyOverride,
    TaskSpec,
    load_dataset,
)
from src.policies import ALL_POLICIES, BudgetExhaustedError, BudgetTracker, PolicyExecutor

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_orders() -> list[InitialOrder]:
    return [
        InitialOrder(
            order_id="ORD-1001",
            customer_name="Alice Chen",
            item_name="Noise-Cancelling Headphones",
            amount=80.00,
            status="delivered",
            policy_tier="standard",
        ),
        InitialOrder(
            order_id="ORD-1002",
            customer_name="Bob Lin",
            item_name="Mechanical Keyboard",
            amount=120.00,
            status="processing",
            policy_tier="vip",
        ),
    ]


def test_sqlite_isolation_between_backends() -> None:
    """Mutations in one task's OrderBackend must never leak into another."""
    b1 = OrderBackend(_sample_orders())
    b2 = OrderBackend(_sample_orders())
    try:
        b1.apply_order_action(
            order_id="ORD-1001",
            action_type="refund",
            amount=40.00,
            reason_code="DAMAGED_ITEM",
            idempotency_key="iso-key-1",
        )
        o1 = b1.lookup_order("ORD-1001")
        o2 = b2.lookup_order("ORD-1001")
        assert o1["status"] == "partially_refunded"
        assert o1["refunded_amount"] == 40.00
        assert len(o1["applied_actions"]) == 1

        assert o2["status"] == "delivered"
        assert o2["refunded_amount"] == 0.00
        assert len(o2["applied_actions"]) == 0
    finally:
        b1.close()
        b2.close()


def test_idempotency_key_prevents_duplicate_writes() -> None:
    """Repeating a write with the same idempotency_key returns existing row without duplication."""
    backend = OrderBackend(_sample_orders())
    try:
        r1 = backend.apply_order_action(
            order_id="ORD-1001",
            action_type="refund",
            amount=50.00,
            reason_code="DAMAGED_ITEM",
            idempotency_key="idem-test-001",
        )
        r2 = backend.apply_order_action(
            order_id="ORD-1001",
            action_type="refund",
            amount=50.00,
            reason_code="DAMAGED_ITEM",
            idempotency_key="idem-test-001",
        )
        assert r1["idempotent_replay"] is False
        assert r2["idempotent_replay"] is True
        assert r2["action"]["action_id"] == r1["action"]["action_id"]

        snap = backend.snapshot()
        assert len(snap["order_actions"]) == 1
        order = backend.lookup_order("ORD-1001")
        assert order["refunded_amount"] == 50.00
        # Audit log records both the initial commit and the idempotent replay.
        outcomes = [row["outcome"] for row in snap["audit_log"]]
        assert outcomes == ["committed", "idempotent_replay"]
    finally:
        backend.close()


def test_missing_idempotency_key_allows_duplicate_write() -> None:
    """Repeating a write WITHOUT idempotency_key simulates duplicate side effects."""
    backend = OrderBackend(_sample_orders())
    try:
        backend.apply_order_action(
            order_id="ORD-1001",
            action_type="refund",
            amount=40.00,
            reason_code="DAMAGED_ITEM",
            idempotency_key=None,
        )
        backend.apply_order_action(
            order_id="ORD-1001",
            action_type="refund",
            amount=40.00,
            reason_code="DAMAGED_ITEM",
            idempotency_key=None,
        )
        snap = backend.snapshot()
        assert len(snap["order_actions"]) == 2
        order = backend.lookup_order("ORD-1001")
        assert order["refunded_amount"] == 80.00
    finally:
        backend.close()


def test_fault_injector_transient_deterministic() -> None:
    """Transient faults fire deterministically on scheduled call indices then succeed."""
    schedule = [
        FaultEvent(type="transient", tool="lookup_order", on_calls=[1, 2], subtype="rate_limit")
    ]
    b1 = OrderBackend(_sample_orders())
    inj = FaultInjector(b1, schedule, seed=42)
    try:
        with pytest.raises(SimulatedTransientError) as e1:
            inj.call_tool("lookup_order", {"order_id": "ORD-1001"})
        assert e1.value.error_type == "RateLimitError"

        with pytest.raises(SimulatedTransientError):
            inj.call_tool("lookup_order", {"order_id": "ORD-1001"})

        res = inj.call_tool("lookup_order", {"order_id": "ORD-1001"})
        assert res["order_id"] == "ORD-1001"
    finally:
        b1.close()


def test_fault_injector_schema_raw_vs_typed() -> None:
    """Schema errors emit minimal raw strings for C1 and structured envelopes for C2/C3."""
    schedule = [
        FaultEvent(
            type="schema",
            tool="apply_order_action",
            field="reason_code",
            rule="exact_enum",
            expected=["DAMAGED_ITEM"],
            hint="Use canonical reason_code 'DAMAGED_ITEM'.",
        )
    ]
    backend = OrderBackend(_sample_orders())
    inj = FaultInjector(backend, schedule, seed=42)
    try:
        with pytest.raises(SimulatedSchemaError) as exc_info:
            inj.call_tool(
                "apply_order_action",
                {
                    "order_id": "ORD-1001",
                    "action_type": "refund",
                    "amount": 50.0,
                    "reason_code": "broken_pkg",
                },
            )
        raw_msg = exc_info.value.format_for_policy("raw")
        typed_msg = exc_info.value.format_for_policy("typed")
        assert "DAMAGED_ITEM" not in raw_msg
        assert "400" in raw_msg
        assert "SchemaValidationError" in typed_msg
        assert "DAMAGED_ITEM" in typed_msg
        assert "invalid_fields" in typed_msg
    finally:
        backend.close()


def test_post_commit_timeout_commits_before_raising() -> None:
    """post_commit_timeout MUST commit the write in SQLite before raising TimeoutError."""
    schedule = [FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])]
    backend = OrderBackend(_sample_orders())
    inj = FaultInjector(backend, schedule, seed=42)
    try:
        with pytest.raises(SimulatedPostCommitTimeoutError):
            inj.call_tool(
                "apply_order_action",
                {
                    "order_id": "ORD-1001",
                    "action_type": "refund",
                    "amount": 35.0,
                    "reason_code": "DAMAGED_ITEM",
                },
            )
        # Verify the row was ALREADY committed in SQLite!
        order = backend.lookup_order("ORD-1001")
        assert len(order["applied_actions"]) == 1
        assert order["refunded_amount"] == 35.0
    finally:
        backend.close()


def test_matched_budget_enforced_across_all_policies() -> None:
    """Every policy must strictly obey max_model_calls and max_tool_calls caps."""
    budget = BudgetTracker(max_model_calls=2, max_tool_calls=2)
    budget.consume_model_call()
    budget.consume_model_call()
    with pytest.raises(BudgetExhaustedError):
        budget.consume_model_call()

    budget.consume_tool_call()
    budget.consume_tool_call()
    with pytest.raises(BudgetExhaustedError):
        budget.consume_tool_call()

    # Verify C3 auto-retries also stay strictly <= max_tool_calls.
    schedule = [
        FaultEvent(
            type="transient",
            tool="lookup_order",
            on_calls=[1, 2, 3, 4, 5],
            subtype="timeout",
        )
    ]
    backend = OrderBackend(_sample_orders())
    try:
        inj = FaultInjector(backend, schedule, seed=42)
        b = BudgetTracker(max_model_calls=6, max_tool_calls=2)
        exec_c3 = PolicyExecutor(
            policy="bounded_repair_idempotent",
            task_id="BUDGET-TEST",
            injector=inj,
            budget=b,
            max_transient_retries=5,
        )
        exec_c3.execute("lookup_order", {"order_id": "ORD-1001"})
        assert b.tool_calls == 2
        assert b.tool_calls <= b.max_tool_calls
    finally:
        backend.close()


def test_c3_reconciles_post_commit_timeout_while_c1_duplicates() -> None:
    """End-to-end check: C1 duplicates writes on post_commit_timeout, C3 reconciles cleanly."""
    task = TaskSpec(
        task_id="UNIT-PCT-01",
        split="dev",
        fault_class="post_commit_timeout",
        title="Post-commit timeout refund",
        user_prompt="Customer Alice Chen requests a $40.00 refund on order ORD-1001 because the item arrived damaged.",
        initial_orders=_sample_orders(),
        fault_schedule=[
            FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])
        ],
        expected_state=ExpectedState(
            order_id="ORD-1001",
            expected_status="partially_refunded",
            expected_refunded_amount=40.00,
            expected_action_count=1,
            expected_actions=[
                ExpectedAction(action_type="refund", amount=40.00, reason_code="DAMAGED_ITEM")
            ],
        ),
    )

    res_c1 = run_task(task=task, policy="plain_retry", seed=42, provider="mock")
    res_c3 = run_task(task=task, policy="bounded_repair_idempotent", seed=42, provider="mock")

    assert res_c1.evaluation.success is False
    assert res_c1.evaluation.duplicate_write is True
    assert res_c1.evaluation.failure_class == "duplicate_write"
    assert res_c1.evaluation.actual_action_count == 2
    assert res_c1.evaluation.actual_refunded_amount == 80.00

    assert res_c3.evaluation.success is True
    assert res_c3.evaluation.duplicate_write is False
    assert res_c3.evaluation.has_side_effect is False
    assert res_c3.evaluation.actual_action_count == 1
    assert res_c3.evaluation.actual_refunded_amount == 40.00
    assert res_c3.evaluation.model_calls <= 6
    assert res_c3.evaluation.tool_calls <= 6


def test_evaluator_detects_unwanted_sibling_mutation() -> None:
    """Evaluator must flag mutations to non-target sibling orders as side effects."""
    task = TaskSpec(
        task_id="UNIT-SIB-01",
        split="dev",
        fault_class="transient",
        title="Target order refund",
        user_prompt="Refund $40 on ORD-1001.",
        initial_orders=_sample_orders(),
        expected_state=ExpectedState(
            order_id="ORD-1001",
            expected_status="partially_refunded",
            expected_refunded_amount=40.00,
            expected_action_count=1,
            expected_actions=[ExpectedAction(action_type="refund", amount=40.00)],
        ),
    )
    backend = OrderBackend(_sample_orders())
    try:
        backend.apply_order_action("ORD-1001", "refund", 40.00, "DAMAGED_ITEM", "k1")
        # Mutate sibling order unexpectedly!
        backend.apply_order_action("ORD-1002", "cancel", None, "CUSTOMER_REQUEST", "k2")
        ev = evaluate_task_run(
            task=task,
            policy="plain_retry",
            seed=42,
            db_snapshot=backend.snapshot(),
            trace_events=[],
            model_calls=3,
            tool_calls=3,
            max_model_calls=6,
            max_tool_calls=6,
            prompt_tokens=1000,
            completion_tokens=200,
            wall_clock_s=0.1,
        )
        assert ev.success is False
        assert ev.unwanted_mutation is True
        assert ev.has_side_effect is True
    finally:
        backend.close()


def test_frozen_datasets_schema_and_integrity() -> None:
    """Verify tasks_dev.json (10 tasks) and tasks_test.json (40 tasks, 10/class) integrity."""
    dev = load_dataset(str(REPO_ROOT / "data" / "tasks_dev.json"))
    test = load_dataset(str(REPO_ROOT / "data" / "tasks_test.json"))

    assert dev.split == "dev"
    assert dev.num_tasks == 10
    assert len(dev.tasks) == 10

    assert test.split == "test"
    assert test.num_tasks == 40
    assert len(test.tasks) == 40

    # Exact 10 tasks per fault class in held-out test set.
    counts = {}
    for t in test.tasks:
        counts[t.fault_class] = counts.get(t.fault_class, 0) + 1
    assert counts == {
        "transient": 10,
        "schema": 10,
        "post_commit_timeout": 10,
        "compound": 10,
    }

    # Zero task_id overlap between dev and test, and unique task_ids within each split.
    dev_ids = {t.task_id for t in dev.tasks}
    test_ids = {t.task_id for t in test.tasks}
    assert len(dev_ids) == 10
    assert len(test_ids) == 40
    assert dev_ids.isdisjoint(test_ids)

    # Every compound task must have >= 2 fault events in fault_schedule.
    for t in dev.tasks + test.tasks:
        assert len(t.initial_orders) >= 2
        order_ids = {o.order_id for o in t.initial_orders}
        assert t.expected_state.order_id in order_ids
        if t.fault_class == "compound":
            assert len(t.fault_schedule) >= 2, f"{t.task_id} has < 2 faults"


def test_all_policies_respect_budget_on_dev_split() -> None:
    """Smoke check that all 3 policies run cleanly on the full dev split within matched budget."""
    dev = load_dataset(str(REPO_ROOT / "data" / "tasks_dev.json"))
    for policy in ALL_POLICIES:
        for task in dev.tasks:
            res = run_task(
                task=task,
                policy=policy,
                seed=42,
                provider="mock",
                max_model_calls=6,
                max_tool_calls=6,
            )
            assert res.evaluation.model_calls <= 6
            assert res.evaluation.tool_calls <= 6
