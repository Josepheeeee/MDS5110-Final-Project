"""Pydantic data models for tasks, orders, faults, traces, and evaluation."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

FaultClass = Literal["transient", "schema", "post_commit_timeout", "compound"]
PolicyName = Literal["plain_retry", "typed_error", "bounded_repair_idempotent"]
ActionType = Literal["refund", "cancel", "replace", "expedite"]
FailureClass = Literal[
    "success",
    "duplicate_write",
    "budget_exhausted",
    "schema_unrepaired",
    "semantic_error",
    "wrong_state",
]


class InitialOrder(BaseModel):
    """Initial row seeded into the isolated SQLite orders table."""

    order_id: str
    customer_name: str
    item_name: str
    amount: float
    status: str
    policy_tier: Literal["standard", "vip", "warranty", "final_sale"]
    refunded_amount: float = 0.0
    notes: str = ""


class PolicyOverride(BaseModel):
    """Optional task-specific policy override for a given order_id."""

    allowed_actions: list[str] | None = None
    max_refund_amount: float | None = None
    required_reason_codes: dict[str, list[str]] | None = None
    note: str | None = None


class FaultEvent(BaseModel):
    """Deterministic fault injection specification for a task."""

    type: Literal["transient", "schema", "post_commit_timeout"]
    tool: Literal["lookup_order", "check_policy", "apply_order_action"]
    on_calls: list[int] = Field(default_factory=list)
    subtype: Literal["timeout", "rate_limit"] | None = None
    field: str | None = None
    rule: Literal["exact_enum", "max_value", "regex", "require_null"] | None = None
    expected: Any = None
    hint: str | None = None


class ExpectedAction(BaseModel):
    """Expected committed action in order_actions."""

    action_type: ActionType
    amount: float | None = None
    reason_code: str | None = None


class ExpectedState(BaseModel):
    """Ground-truth final SQLite state checked independently of any LLM."""

    order_id: str
    expected_status: str
    expected_refunded_amount: float = 0.0
    expected_action_count: int = 1
    expected_actions: list[ExpectedAction] = Field(default_factory=list)
    forbid_duplicate_writes: bool = True


class TaskSpec(BaseModel):
    """Single self-contained benchmark task."""

    task_id: str
    split: Literal["dev", "test"]
    fault_class: FaultClass
    title: str
    user_prompt: str
    initial_orders: list[InitialOrder]
    policy_overrides: dict[str, PolicyOverride] = Field(default_factory=dict)
    fault_schedule: list[FaultEvent] = Field(default_factory=list)
    expected_state: ExpectedState


class DatasetFile(BaseModel):
    """Frozen benchmark dataset container with SHA-256 integrity checksum."""

    dataset_name: str
    version: str
    split: Literal["dev", "test"]
    num_tasks: int
    checksum_sha256: str
    tasks: list[TaskSpec]


def compute_tasks_checksum(tasks: list[TaskSpec]) -> str:
    """Compute a deterministic SHA-256 checksum over canonical task payloads."""
    canonical = json.dumps(
        [t.model_dump(mode="json") for t in tasks],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_dataset(path: str) -> DatasetFile:
    """Load and validate a frozen benchmark dataset JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    dataset = DatasetFile.model_validate(raw)
    if dataset.num_tasks != len(dataset.tasks):
        raise ValueError(
            f"Dataset num_tasks ({dataset.num_tasks}) != len(tasks) ({len(dataset.tasks)})"
        )
    actual_checksum = compute_tasks_checksum(dataset.tasks)
    if actual_checksum != dataset.checksum_sha256:
        raise ValueError(
            f"Dataset checksum mismatch for {path}: expected {dataset.checksum_sha256}, "
            f"got {actual_checksum}"
        )
    return dataset
