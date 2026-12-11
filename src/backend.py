"""Isolated per-task SQLite order-support backend with 3 tools and audit logging."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

from src.models import InitialOrder, PolicyOverride

VALID_ACTIONS: tuple[str, ...] = ("refund", "cancel", "replace", "expedite")
ORDER_ID_PATTERN = re.compile(r"^ORD-\d{4}$")

DEFAULT_REASON_CODES: dict[str, list[str]] = {
    "refund": [
        "DAMAGED_ITEM",
        "LATE_DELIVERY",
        "WRONG_ITEM",
        "DUPLICATE_CHARGE",
        "DEFECTIVE_UNIT",
        "CUSTOMER_REMORSE",
        "VIP_COURTESY",
        "PRICE_ADJUSTMENT",
    ],
    "cancel": [
        "CUSTOMER_REQUEST",
        "OUT_OF_STOCK",
        "ADDRESS_ERROR",
        "DUPLICATE_ORDER",
        "SHIPPING_DELAY",
    ],
    "replace": [
        "DAMAGED_ITEM",
        "DEFECTIVE_UNIT",
        "WRONG_ITEM",
        "MISSING_PARTS",
        "LOST_IN_TRANSIT",
    ],
    "expedite": [
        "SHIPPING_DELAY",
        "VIP_COURTESY",
        "LATE_DELIVERY",
        "URGENT_EVENT",
        "CARRIER_RESCHEDULE",
    ],
}


class BackendSchemaError(ValueError):
    """Structured schema or parameter validation error raised by OrderBackend."""

    def __init__(
        self,
        message: str,
        *,
        invalid_fields: list[str],
        expected_schema: dict[str, Any],
        hint: str,
    ) -> None:
        super().__init__(message)
        self.raw_message = message
        self.invalid_fields = invalid_fields
        self.expected_schema = expected_schema
        self.hint = hint


class OrderBackend:
    """Isolated SQLite order-support backend for a single task execution."""

    def __init__(
        self,
        initial_orders: list[InitialOrder],
        policy_overrides: dict[str, PolicyOverride] | None = None,
        db_path: str = ":memory:",
    ) -> None:
        self.db_path = db_path
        self.policy_overrides = policy_overrides or {}
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_orders(initial_orders)

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                item_name TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL,
                policy_tier TEXT NOT NULL,
                refunded_amount REAL NOT NULL DEFAULT 0.0,
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE order_actions (
                action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                amount REAL,
                reason_code TEXT NOT NULL,
                idempotency_key TEXT UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE audit_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                amount REAL,
                reason_code TEXT NOT NULL,
                idempotency_key TEXT,
                outcome TEXT NOT NULL,
                detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def _seed_orders(self, initial_orders: list[InitialOrder]) -> None:
        cur = self._conn.cursor()
        for order in initial_orders:
            cur.execute(
                """
                INSERT INTO orders (
                    order_id, customer_name, item_name, amount,
                    status, policy_tier, refunded_amount, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    order.customer_name,
                    order.item_name,
                    round(float(order.amount), 2),
                    order.status,
                    order.policy_tier,
                    round(float(order.refunded_amount), 2),
                    order.notes,
                ),
            )
        self._conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _validate_order_id(self, order_id: Any) -> str:
        if not isinstance(order_id, str) or not ORDER_ID_PATTERN.match(order_id):
            raise BackendSchemaError(
                "Error 400: Invalid order_id parameter",
                invalid_fields=["order_id"],
                expected_schema={
                    "order_id": {
                        "type": "string",
                        "pattern": "^ORD-\\d{4}$",
                        "example": "ORD-1001",
                    }
                },
                hint="Format order_id as 'ORD-XXXX' with exactly 4 digits (e.g., 'ORD-1001').",
            )
        return order_id

    def _fetch_order_row(self, order_id: str) -> sqlite3.Row:
        cur = self._conn.cursor()
        row = cur.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None:
            existing = [
                r["order_id"]
                for r in cur.execute("SELECT order_id FROM orders ORDER BY order_id").fetchall()
            ]
            raise BackendSchemaError(
                f"Error 404: Order '{order_id}' not found",
                invalid_fields=["order_id"],
                expected_schema={"order_id": {"type": "string", "enum": existing}},
                hint=f"Order '{order_id}' does not exist. Verify the exact order_id.",
            )
        return row

    def _compute_policy(self, order_row: sqlite3.Row, action_type: str) -> dict[str, Any]:
        order_id = order_row["order_id"]
        tier = order_row["policy_tier"]
        status = order_row["status"]
        order_amount = round(float(order_row["amount"]), 2)

        # Base eligibility matrix by tier and order status.
        if tier == "vip":
            if status == "delivered":
                allowed = ["refund", "replace"]
            elif status == "processing":
                allowed = ["cancel", "expedite", "refund"]
            else:
                allowed = ["refund", "replace", "expedite"]
            max_amount = order_amount
            note = "VIP tier allows full order refund and priority resolution."
        elif tier == "standard":
            if status == "delivered":
                allowed = ["refund", "replace"]
            elif status == "processing":
                allowed = ["cancel", "expedite", "refund"]
            else:
                allowed = ["refund", "replace", "expedite"]
            max_amount = round(min(order_amount, 100.0), 2)
            note = "Standard tier caps self-service refunds at $100.00."
        elif tier == "warranty":
            if status == "delivered":
                allowed = ["replace", "refund"]
            elif status == "processing":
                allowed = ["cancel", "expedite"]
            else:
                allowed = ["replace", "expedite", "refund"]
            max_amount = round(min(order_amount, 150.0), 2)
            note = "Warranty tier covers replacement or refund up to $150.00."
        else:  # final_sale
            if status == "processing":
                allowed = ["cancel"]
            else:
                allowed = ["replace"]
            max_amount = 0.0
            note = "Final-sale items are non-refundable; replacement only if defective."

        reason_codes = list(DEFAULT_REASON_CODES.get(action_type, []))

        override = self.policy_overrides.get(order_id)
        if override is not None:
            if override.allowed_actions is not None:
                allowed = list(override.allowed_actions)
            if override.max_refund_amount is not None:
                max_amount = round(float(override.max_refund_amount), 2)
            if override.required_reason_codes and action_type in override.required_reason_codes:
                reason_codes = list(override.required_reason_codes[action_type])
            if override.note is not None:
                note = override.note

        return {
            "order_id": order_id,
            "action_type": action_type,
            "eligible": action_type in allowed,
            "allowed_actions": allowed,
            "max_amount": max_amount if action_type == "refund" else None,
            "required_reason_codes": reason_codes,
            "policy_tier": tier,
            "current_status": status,
            "refunded_amount": round(float(order_row["refunded_amount"]), 2),
            "note": note,
        }

    def record_rejected_audit(
        self,
        order_id: str,
        action_type: str,
        amount: float | None,
        reason_code: str,
        idempotency_key: str | None,
        detail: str,
    ) -> None:
        """Record a rejected write attempt in audit_log."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO audit_log (
                order_id, action_type, amount, reason_code,
                idempotency_key, outcome, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(order_id),
                str(action_type),
                amount if isinstance(amount, (int, float)) else None,
                str(reason_code),
                idempotency_key,
                "rejected",
                detail,
                self._now_iso(),
            ),
        )
        self._conn.commit()

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        """Read-only lookup of an order and all applied actions."""
        oid = self._validate_order_id(order_id)
        row = self._fetch_order_row(oid)
        cur = self._conn.cursor()
        actions = [
            dict(r)
            for r in cur.execute(
                """
                SELECT action_id, order_id, action_type, amount, reason_code, idempotency_key, created_at
                FROM order_actions
                WHERE order_id = ?
                ORDER BY action_id ASC
                """,
                (oid,),
            ).fetchall()
        ]
        result = dict(row)
        result["applied_actions"] = actions
        return result

    def check_policy(self, order_id: str, action_type: str) -> dict[str, Any]:
        """Read-only policy eligibility check for an order and action_type."""
        oid = self._validate_order_id(order_id)
        if not isinstance(action_type, str) or action_type not in VALID_ACTIONS:
            raise BackendSchemaError(
                "Error 400: Invalid action_type parameter",
                invalid_fields=["action_type"],
                expected_schema={
                    "action_type": {"type": "string", "enum": list(VALID_ACTIONS)}
                },
                hint=f"action_type must be one of {list(VALID_ACTIONS)}.",
            )
        row = self._fetch_order_row(oid)
        return self._compute_policy(row, action_type)

    def apply_order_action(
        self,
        order_id: str,
        action_type: str,
        amount: float | None = None,
        reason_code: str = "",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Stateful write tool that mutates orders, inserts order_actions, and logs to audit_log.

        When idempotency_key is provided and already exists in order_actions, returns the
        existing committed record without inserting a duplicate write or double-mutating orders.
        """
        cur = self._conn.cursor()

        # 1. Idempotency check BEFORE any write mutation.
        if idempotency_key is not None and str(idempotency_key).strip() != "":
            existing = cur.execute(
                "SELECT * FROM order_actions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                cur.execute(
                    """
                    INSERT INTO audit_log (
                        order_id, action_type, amount, reason_code,
                        idempotency_key, outcome, detail, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        existing["order_id"],
                        existing["action_type"],
                        existing["amount"],
                        existing["reason_code"],
                        idempotency_key,
                        "idempotent_replay",
                        "Matched existing idempotency_key; duplicate write prevented.",
                        self._now_iso(),
                    ),
                )
                self._conn.commit()
                order_state = self.lookup_order(existing["order_id"])
                return {
                    "ok": True,
                    "status": "already_committed",
                    "idempotent_replay": True,
                    "action": dict(existing),
                    "order": order_state,
                }

        # 2. Strict argument validation.
        try:
            oid = self._validate_order_id(order_id)
        except BackendSchemaError as exc:
            self.record_rejected_audit(
                str(order_id), str(action_type), None, str(reason_code), idempotency_key, exc.raw_message
            )
            raise

        if not isinstance(action_type, str) or action_type not in VALID_ACTIONS:
            err = BackendSchemaError(
                "Error 400: Invalid action_type in apply_order_action",
                invalid_fields=["action_type"],
                expected_schema={
                    "action_type": {"type": "string", "enum": list(VALID_ACTIONS)}
                },
                hint=f"Use a valid action_type from {list(VALID_ACTIONS)}.",
            )
            self.record_rejected_audit(
                oid, str(action_type), None, str(reason_code), idempotency_key, err.raw_message
            )
            raise err

        try:
            order_row = self._fetch_order_row(oid)
        except BackendSchemaError as exc:
            self.record_rejected_audit(
                oid, action_type, None, str(reason_code), idempotency_key, exc.raw_message
            )
            raise

        policy = self._compute_policy(order_row, action_type)
        if not policy["eligible"]:
            err = BackendSchemaError(
                "Error 400: Action not permitted by order policy",
                invalid_fields=["action_type"],
                expected_schema={
                    "action_type": {"type": "string", "enum": policy["allowed_actions"]}
                },
                hint=(
                    f"Action '{action_type}' is not allowed for order {oid} "
                    f"(tier={policy['policy_tier']}, status={policy['current_status']}). "
                    f"Allowed actions: {policy['allowed_actions']}."
                ),
            )
            self.record_rejected_audit(
                oid, action_type, None, str(reason_code), idempotency_key, err.raw_message
            )
            raise err

        valid_reasons = policy["required_reason_codes"]
        if not isinstance(reason_code, str) or reason_code not in valid_reasons:
            err = BackendSchemaError(
                "Error 400: Invalid reason_code in apply_order_action",
                invalid_fields=["reason_code"],
                expected_schema={
                    "reason_code": {
                        "type": "string",
                        "enum": valid_reasons,
                        "pattern": "^[A-Z0-9_]+$",
                    }
                },
                hint=f"Provide an exact uppercase reason_code from {valid_reasons}.",
            )
            self.record_rejected_audit(
                oid, action_type, None, str(reason_code), idempotency_key, err.raw_message
            )
            raise err

        normalized_amount: float | None = None
        if action_type == "refund":
            max_amount = float(policy["max_amount"])
            if (
                amount is None
                or isinstance(amount, bool)
                or not isinstance(amount, (int, float))
                or float(amount) <= 0.0
                or float(amount) > max_amount + 1e-6
            ):
                err = BackendSchemaError(
                    "Error 400: Invalid refund amount",
                    invalid_fields=["amount"],
                    expected_schema={
                        "amount": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "maximum": max_amount,
                        }
                    },
                    hint=(
                        f"For action_type='refund', amount must be a positive number "
                        f"<= {max_amount:.2f} (policy cap for {oid})."
                    ),
                )
                self.record_rejected_audit(
                    oid, action_type, None, reason_code, idempotency_key, err.raw_message
                )
                raise err
            normalized_amount = round(float(amount), 2)
        else:
            if amount is not None:
                err = BackendSchemaError(
                    "Error 400: Unexpected amount for non-refund action",
                    invalid_fields=["amount"],
                    expected_schema={"amount": {"type": "null"}},
                    hint=f"Omit 'amount' (must be null/None) when action_type='{action_type}'.",
                )
                self.record_rejected_audit(
                    oid, action_type, None, reason_code, idempotency_key, err.raw_message
                )
                raise err

        # 3. Commit stateful write transaction.
        now = self._now_iso()
        cur.execute(
            """
            INSERT INTO order_actions (
                order_id, action_type, amount, reason_code, idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                oid,
                action_type,
                normalized_amount,
                reason_code,
                idempotency_key if idempotency_key else None,
                now,
            ),
        )
        action_id = cur.lastrowid

        current_refunded = round(float(order_row["refunded_amount"]), 2)
        order_total = round(float(order_row["amount"]), 2)
        if action_type == "refund":
            assert normalized_amount is not None
            new_refunded = round(current_refunded + normalized_amount, 2)
            new_status = "refunded" if new_refunded >= order_total - 1e-6 else "partially_refunded"
            cur.execute(
                "UPDATE orders SET status = ?, refunded_amount = ? WHERE order_id = ?",
                (new_status, new_refunded, oid),
            )
        elif action_type == "cancel":
            cur.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (oid,))
        elif action_type == "replace":
            cur.execute(
                "UPDATE orders SET status = 'replacement_ordered' WHERE order_id = ?",
                (oid,),
            )
        elif action_type == "expedite":
            cur.execute("UPDATE orders SET status = 'expedited' WHERE order_id = ?", (oid,))

        cur.execute(
            """
            INSERT INTO audit_log (
                order_id, action_type, amount, reason_code,
                idempotency_key, outcome, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                oid,
                action_type,
                normalized_amount,
                reason_code,
                idempotency_key,
                "committed",
                f"Committed action_id={action_id}",
                now,
            ),
        )
        self._conn.commit()

        action_row = dict(
            cur.execute("SELECT * FROM order_actions WHERE action_id = ?", (action_id,)).fetchone()
        )
        updated_order = self.lookup_order(oid)
        return {
            "ok": True,
            "status": "committed",
            "idempotent_replay": False,
            "action": action_row,
            "order": updated_order,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return full deterministic snapshot of all SQLite tables."""
        cur = self._conn.cursor()
        orders = [
            dict(r)
            for r in cur.execute("SELECT * FROM orders ORDER BY order_id ASC").fetchall()
        ]
        actions = [
            dict(r)
            for r in cur.execute("SELECT * FROM order_actions ORDER BY action_id ASC").fetchall()
        ]
        audit = [
            dict(r)
            for r in cur.execute("SELECT * FROM audit_log ORDER BY log_id ASC").fetchall()
        ]
        return {
            "orders": orders,
            "order_actions": actions,
            "audit_log": audit,
        }

    def close(self) -> None:
        self._conn.close()
