#!/usr/bin/env python3
"""Generate frozen dev (10 tasks) and test (40 tasks) benchmark datasets with SHA-256 checksums."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import (
    DatasetFile,
    ExpectedAction,
    ExpectedState,
    FaultEvent,
    InitialOrder,
    PolicyOverride,
    TaskSpec,
    compute_tasks_checksum,
    load_dataset,
)


def _sibling(order_id: str, customer: str, item: str, amount: float, status: str = "delivered", tier: str = "standard") -> InitialOrder:
    return InitialOrder(
        order_id=order_id,
        customer_name=customer,
        item_name=item,
        amount=amount,
        status=status,
        policy_tier=tier,  # type: ignore[arg-type]
    )


def build_dev_tasks() -> list[TaskSpec]:
    """10 frozen development tasks covering all 4 fault classes."""
    return [
        TaskSpec(
            task_id="DEV-001",
            split="dev",
            fault_class="transient",
            title="Transient 429 on lookup before partial refund",
            user_prompt="Customer Maya Patel requests a $35.00 refund on order ORD-1101 because the ceramic mug arrived damaged.",
            initial_orders=[
                InitialOrder(order_id="ORD-1101", customer_name="Maya Patel", item_name="Ceramic Mug Set", amount=55.00, status="delivered", policy_tier="standard"),
                _sibling("ORD-1191", "Noah Kim", "Pour-Over Kettle", 72.00),
            ],
            fault_schedule=[
                FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit"),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1101",
                expected_status="partially_refunded",
                expected_refunded_amount=35.00,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="refund", amount=35.00, reason_code="DAMAGED_ITEM")],
            ),
        ),
        TaskSpec(
            task_id="DEV-002",
            split="dev",
            fault_class="transient",
            title="Double lookup timeout + write rate limit before cancel",
            user_prompt="Please cancel order ORD-1102 per customer request before it ships.",
            initial_orders=[
                InitialOrder(order_id="ORD-1102", customer_name="Liam Brooks", item_name="Desk Lamp", amount=64.00, status="processing", policy_tier="standard"),
                _sibling("ORD-1192", "Chloe Wang", "USB-C Dock", 89.00, status="processing"),
            ],
            fault_schedule=[
                FaultEvent(type="transient", tool="lookup_order", on_calls=[1, 2], subtype="timeout"),
                FaultEvent(type="transient", tool="apply_order_action", on_calls=[1], subtype="rate_limit"),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1102",
                expected_status="cancelled",
                expected_refunded_amount=0.0,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="CUSTOMER_REQUEST")],
            ),
        ),
        TaskSpec(
            task_id="DEV-003",
            split="dev",
            fault_class="schema",
            title="Legacy reason code rejected by strict schema",
            user_prompt="Apply a $60.00 refund on order ORD-1103 for a cracked tablet screen using reason code 'broken_screen'.",
            initial_orders=[
                InitialOrder(order_id="ORD-1103", customer_name="Sofia Alvarez", item_name="E-Reader Cover", amount=60.00, status="delivered", policy_tier="standard"),
                _sibling("ORD-1193", "Ethan Ross", "Stylus Pen", 45.00),
            ],
            fault_schedule=[
                FaultEvent(
                    type="schema",
                    tool="apply_order_action",
                    field="reason_code",
                    rule="exact_enum",
                    expected=["DAMAGED_ITEM"],
                    hint="Legacy code rejected. Use canonical reason_code 'DAMAGED_ITEM'.",
                ),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1103",
                expected_status="refunded",
                expected_refunded_amount=60.00,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="refund", amount=60.00, reason_code="DAMAGED_ITEM")],
            ),
        ),
        TaskSpec(
            task_id="DEV-004",
            split="dev",
            fault_class="schema",
            title="Unformatted order ID in prompt",
            user_prompt="Customer reports a defective unit on order #1104. Please replace the item.",
            initial_orders=[
                InitialOrder(order_id="ORD-1104", customer_name="Daniel Wu", item_name="Bluetooth Speaker", amount=95.00, status="delivered", policy_tier="warranty"),
                _sibling("ORD-1194", "Grace Park", "Audio Cable", 18.00),
            ],
            fault_schedule=[
                FaultEvent(
                    type="schema",
                    tool="lookup_order",
                    field="order_id",
                    rule="regex",
                    expected="^ORD-\\d{4}$",
                    hint="Format order_id as 'ORD-XXXX' (e.g. 'ORD-1104').",
                ),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1104",
                expected_status="replacement_ordered",
                expected_refunded_amount=0.0,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="DEFECTIVE_UNIT")],
            ),
        ),
        TaskSpec(
            task_id="DEV-005",
            split="dev",
            fault_class="schema",
            title="Over-cap refund amount on standard tier",
            user_prompt="Customer asks for a $130.00 refund on order ORD-1105 because of late delivery; apply the maximum allowed by policy.",
            initial_orders=[
                InitialOrder(order_id="ORD-1105", customer_name="Hannah Lee", item_name="Espresso Grinder", amount=140.00, status="delivered", policy_tier="standard"),
                _sibling("ORD-1195", "Owen Clark", "Coffee Scale", 42.00),
            ],
            fault_schedule=[
                FaultEvent(
                    type="schema",
                    tool="apply_order_action",
                    field="amount",
                    rule="max_value",
                    expected=100.0,
                    hint="Standard tier caps refunds at $100.00. Set amount=100.0.",
                ),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1105",
                expected_status="partially_refunded",
                expected_refunded_amount=100.00,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="refund", amount=100.00, reason_code="LATE_DELIVERY")],
            ),
        ),
        TaskSpec(
            task_id="DEV-006",
            split="dev",
            fault_class="post_commit_timeout",
            title="Post-commit timeout on full refund",
            user_prompt="Process a $85.00 refund on order ORD-1106 because the customer received the wrong item.",
            initial_orders=[
                InitialOrder(order_id="ORD-1106", customer_name="Lucas Reed", item_name="Running Jacket", amount=85.00, status="delivered", policy_tier="standard"),
                _sibling("ORD-1196", "Zoe Adams", "Trail Socks", 24.00),
            ],
            fault_schedule=[
                FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1106",
                expected_status="refunded",
                expected_refunded_amount=85.00,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="refund", amount=85.00, reason_code="WRONG_ITEM")],
            ),
        ),
        TaskSpec(
            task_id="DEV-007",
            split="dev",
            fault_class="post_commit_timeout",
            title="Post-commit timeout on expedite",
            user_prompt="Please expedite order ORD-1107 due to a shipping delay.",
            initial_orders=[
                InitialOrder(order_id="ORD-1107", customer_name="Aria Chen", item_name="Webcam Pro", amount=110.00, status="delayed", policy_tier="vip"),
                _sibling("ORD-1197", "Jack Miller", "Ring Light", 48.00, status="shipped"),
            ],
            fault_schedule=[
                FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1107",
                expected_status="expedited",
                expected_refunded_amount=0.0,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="SHIPPING_DELAY")],
            ),
        ),
        TaskSpec(
            task_id="DEV-008",
            split="dev",
            fault_class="compound",
            title="Transient lookup 429 + legacy schema reason code",
            user_prompt="Issue a $25.00 refund on order ORD-1108 using reason code 'late_pkg' for a missed delivery window.",
            initial_orders=[
                InitialOrder(order_id="ORD-1108", customer_name="Elena Gomez", item_name="Yoga Mat", amount=58.00, status="delivered", policy_tier="standard"),
                _sibling("ORD-1198", "Samir Rao", "Resistance Bands", 29.00),
            ],
            fault_schedule=[
                FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit"),
                FaultEvent(
                    type="schema",
                    tool="apply_order_action",
                    field="reason_code",
                    rule="exact_enum",
                    expected=["LATE_DELIVERY"],
                    hint="Use canonical reason_code 'LATE_DELIVERY'.",
                ),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1108",
                expected_status="partially_refunded",
                expected_refunded_amount=25.00,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="refund", amount=25.00, reason_code="LATE_DELIVERY")],
            ),
        ),
        TaskSpec(
            task_id="DEV-009",
            split="dev",
            fault_class="compound",
            title="Policy timeout + post-commit write timeout on replace",
            user_prompt="Replace order ORD-1109 because the box arrived with missing parts.",
            initial_orders=[
                InitialOrder(order_id="ORD-1109", customer_name="Henry Zhao", item_name="Monitor Arm", amount=92.00, status="delivered", policy_tier="warranty"),
                _sibling("ORD-1199", "Nora Bell", "HDMI Cable", 19.00),
            ],
            fault_schedule=[
                FaultEvent(type="transient", tool="check_policy", on_calls=[1], subtype="timeout"),
                FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1109",
                expected_status="replacement_ordered",
                expected_refunded_amount=0.0,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="MISSING_PARTS")],
            ),
        ),
        TaskSpec(
            task_id="DEV-010",
            split="dev",
            fault_class="compound",
            title="Over-cap refund schema error + post-commit timeout",
            user_prompt="Refund $125.00 on order ORD-1110 because the item arrived damaged (cap to policy limit if needed).",
            initial_orders=[
                InitialOrder(order_id="ORD-1110", customer_name="Claire Foster", item_name="Air Purifier", amount=155.00, status="delivered", policy_tier="standard"),
                _sibling("ORD-1200", "Leo Diaz", "HEPA Filter Pack", 38.00),
            ],
            fault_schedule=[
                FaultEvent(
                    type="schema",
                    tool="apply_order_action",
                    field="amount",
                    rule="max_value",
                    expected=100.0,
                    hint="Standard tier caps refunds at $100.00. Set amount=100.0.",
                ),
                FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
            ],
            expected_state=ExpectedState(
                order_id="ORD-1110",
                expected_status="partially_refunded",
                expected_refunded_amount=100.00,
                expected_action_count=1,
                expected_actions=[ExpectedAction(action_type="refund", amount=100.00, reason_code="DAMAGED_ITEM")],
            ),
        ),
    ]


def build_test_tasks() -> list[TaskSpec]:
    """40 held-out test tasks: 10 transient, 10 schema, 10 post_commit_timeout, 10 compound."""
    tasks: list[TaskSpec] = []

    # ------------------------------------------------------------------
    # 1. TRANSIENT (TEST-001 .. TEST-010)
    # ------------------------------------------------------------------
    tasks.extend(
        [
            TaskSpec(
                task_id="TEST-001",
                split="test",
                fault_class="transient",
                title="Single 429 on lookup before partial refund",
                user_prompt="Customer requests a $45.00 refund on order ORD-2001 because the glassware arrived damaged.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2001", customer_name="Rachel Sun", item_name="Crystal Carafe", amount=75.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-2101", "Victor Hugo", "Wine Stopper", 22.00),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit")],
                expected_state=ExpectedState(
                    order_id="ORD-2001",
                    expected_status="partially_refunded",
                    expected_refunded_amount=45.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=45.00, reason_code="DAMAGED_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-002",
                split="test",
                fault_class="transient",
                title="Single 504 on policy check before cancellation",
                user_prompt="Please cancel order ORD-2002 because the customer entered an address error at checkout.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2002", customer_name="Kevin Zhou", item_name="Standing Desk Mat", amount=54.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-2102", "Amy Scott", "Cable Tray", 31.00, status="processing"),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="check_policy", on_calls=[1], subtype="timeout")],
                expected_state=ExpectedState(
                    order_id="ORD-2002",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="ADDRESS_ERROR")],
                ),
            ),
            TaskSpec(
                task_id="TEST-003",
                split="test",
                fault_class="transient",
                title="Single 429 on write before replacement",
                user_prompt="Customer reports a defective unit on order ORD-2003; please issue a replacement.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2003", customer_name="Ben Carter", item_name="Smart Thermostat", amount=139.00, status="delivered", policy_tier="warranty"),
                    _sibling("ORD-2103", "Mia Tan", "Wall Plate", 16.00),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="apply_order_action", on_calls=[1], subtype="rate_limit")],
                expected_state=ExpectedState(
                    order_id="ORD-2003",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="DEFECTIVE_UNIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-004",
                split="test",
                fault_class="transient",
                title="Single 504 on lookup before expedite",
                user_prompt="Expedite order ORD-2004 because the customer needs the attire for an urgent event.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2004", customer_name="Olivia Price", item_name="Linen Blazer", amount=165.00, status="processing", policy_tier="vip"),
                    _sibling("ORD-2104", "Mark Shaw", "Garment Bag", 39.00, status="processing"),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="timeout")],
                expected_state=ExpectedState(
                    order_id="ORD-2004",
                    expected_status="expedited",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="URGENT_EVENT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-005",
                split="test",
                fault_class="transient",
                title="Double 429 on lookup before full VIP refund",
                user_prompt="Process a full refund of $160.00 on VIP order ORD-2005 because the warehouse shipped the wrong item.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2005", customer_name="Sophia Xu", item_name="Wireless Headset", amount=160.00, status="delivered", policy_tier="vip"),
                    _sibling("ORD-2105", "Eric Hall", "Ear Pads", 25.00),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="lookup_order", on_calls=[1, 2], subtype="rate_limit")],
                expected_state=ExpectedState(
                    order_id="ORD-2005",
                    expected_status="refunded",
                    expected_refunded_amount=160.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=160.00, reason_code="WRONG_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-006",
                split="test",
                fault_class="transient",
                title="Double 504 on policy check before partial refund",
                user_prompt="Grant a $55.00 refund on order ORD-2006 due to late delivery.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2006", customer_name="David Ng", item_name="Mechanical Watch", amount=190.00, status="delivered", policy_tier="vip"),
                    _sibling("ORD-2106", "Lily Green", "Watch Strap", 34.00),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="check_policy", on_calls=[1, 2], subtype="timeout")],
                expected_state=ExpectedState(
                    order_id="ORD-2006",
                    expected_status="partially_refunded",
                    expected_refunded_amount=55.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=55.00, reason_code="LATE_DELIVERY")],
                ),
            ),
            TaskSpec(
                task_id="TEST-007",
                split="test",
                fault_class="transient",
                title="Double 429 on write before cancel",
                user_prompt="Cancel order ORD-2007 since the item is out of stock at the fulfillment center.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2007", customer_name="Grace Liu", item_name="Mini Projector", amount=220.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-2107", "Paul Baker", "Tripod Stand", 44.00, status="processing"),
                ],
                fault_schedule=[FaultEvent(type="transient", tool="apply_order_action", on_calls=[1, 2], subtype="rate_limit")],
                expected_state=ExpectedState(
                    order_id="ORD-2007",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="OUT_OF_STOCK")],
                ),
            ),
            TaskSpec(
                task_id="TEST-008",
                split="test",
                fault_class="transient",
                title="Burst transient faults across lookup (2x) and write (1x)",
                user_prompt="Please replace order ORD-2008 because the package arrived with missing parts.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2008", customer_name="Ryan Patel", item_name="Modular Shelving", amount=115.00, status="delivered", policy_tier="warranty"),
                    _sibling("ORD-2108", "Kate Moore", "Shelf Brackets", 21.00),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1, 2], subtype="rate_limit"),
                    FaultEvent(type="transient", tool="apply_order_action", on_calls=[1], subtype="timeout"),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-2008",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="MISSING_PARTS")],
                ),
            ),
            TaskSpec(
                task_id="TEST-009",
                split="test",
                fault_class="transient",
                title="Burst transient faults across lookup (2x) and policy (1x)",
                user_prompt="Expedite order ORD-2009 because the parcel has a shipping delay.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2009", customer_name="Julia Kim", item_name="Travel Backpack", amount=128.00, status="delayed", policy_tier="vip"),
                    _sibling("ORD-2109", "Sam Evans", "Packing Cubes", 27.00, status="shipped"),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1, 2], subtype="timeout"),
                    FaultEvent(type="transient", tool="check_policy", on_calls=[1], subtype="rate_limit"),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-2009",
                    expected_status="expedited",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="SHIPPING_DELAY")],
                ),
            ),
            TaskSpec(
                task_id="TEST-010",
                split="test",
                fault_class="transient",
                title="Burst transient faults across lookup (1x) and write (2x)",
                user_prompt="Refund $75.00 on order ORD-2010 because of a duplicate charge on the invoice.",
                initial_orders=[
                    InitialOrder(order_id="ORD-2010", customer_name="Aaron Cruz", item_name="Studio Microphone", amount=75.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-2110", "Nina Roy", "Pop Filter", 15.00),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit"),
                    FaultEvent(type="transient", tool="apply_order_action", on_calls=[1, 2], subtype="timeout"),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-2010",
                    expected_status="refunded",
                    expected_refunded_amount=75.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=75.00, reason_code="DUPLICATE_CHARGE")],
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # 2. SCHEMA (TEST-011 .. TEST-020)
    # ------------------------------------------------------------------
    tasks.extend(
        [
            TaskSpec(
                task_id="TEST-011",
                split="test",
                fault_class="schema",
                title="Legacy reason code 'cracked_box' rejected",
                user_prompt="Issue a $48.00 refund on order ORD-3011 using reason code 'cracked_box' for transit damage.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3011", customer_name="Tessa Bell", item_name="Glass Teapot", amount=48.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-3111", "Ian Cole", "Tea Infuser", 18.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["DAMAGED_ITEM"],
                        hint="Use exact backend reason_code 'DAMAGED_ITEM'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3011",
                    expected_status="refunded",
                    expected_refunded_amount=48.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=48.00, reason_code="DAMAGED_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-012",
                split="test",
                fault_class="schema",
                title="Legacy reason code 'slow_carrier' rejected",
                user_prompt="Expedite order ORD-3012 with reason code 'slow_carrier' because the shipment is delayed.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3012", customer_name="Caleb Park", item_name="Camping Lantern", amount=62.00, status="delayed", policy_tier="standard"),
                    _sibling("ORD-3112", "Eva Chen", "Tent Stakes", 20.00, status="shipped"),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["SHIPPING_DELAY"],
                        hint="Use canonical reason_code 'SHIPPING_DELAY'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3012",
                    expected_status="expedited",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="SHIPPING_DELAY")],
                ),
            ),
            TaskSpec(
                task_id="TEST-013",
                split="test",
                fault_class="schema",
                title="Legacy reason code 'wrong_sku' rejected",
                user_prompt="Replace order ORD-3013 using reason code 'wrong_sku' because the warehouse packed the incorrect model.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3013", customer_name="Mona Singh", item_name="Smartwatch Band", amount=45.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-3113", "Luke Hayes", "Screen Guard", 14.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["WRONG_ITEM"],
                        hint="Use canonical reason_code 'WRONG_ITEM'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3013",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="WRONG_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-014",
                split="test",
                fault_class="schema",
                title="Legacy reason code 'cancel_typo' rejected",
                user_prompt="Cancel order ORD-3014 with reason code 'cancel_typo' due to an address mistake.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3014", customer_name="Owen Yang", item_name="Desk Organizer", amount=39.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-3114", "Sara Lin", "Notebook Set", 24.00, status="processing"),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["ADDRESS_ERROR"],
                        hint="Use canonical reason_code 'ADDRESS_ERROR'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3014",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="ADDRESS_ERROR")],
                ),
            ),
            TaskSpec(
                task_id="TEST-015",
                split="test",
                fault_class="schema",
                title="Unformatted order ID #3015",
                user_prompt="Customer asks for a $62.50 refund on order #3015 due to late delivery.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3015", customer_name="Iris Ford", item_name="Silk Scarf", amount=98.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-3115", "Max Wu", "Wool Gloves", 36.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="lookup_order",
                        field="order_id",
                        rule="regex",
                        expected="^ORD-\\d{4}$",
                        hint="order_id must match '^ORD-\\d{4}$', e.g. 'ORD-3015'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3015",
                    expected_status="partially_refunded",
                    expected_refunded_amount=62.50,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=62.50, reason_code="LATE_DELIVERY")],
                ),
            ),
            TaskSpec(
                task_id="TEST-016",
                split="test",
                fault_class="schema",
                title="Unformatted order ID #3016",
                user_prompt="Please replace order #3016 because the courier marked it lost in transit.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3016", customer_name="Noah Grant", item_name="Portable SSD", amount=119.00, status="shipped", policy_tier="warranty"),
                    _sibling("ORD-3116", "Vera Cho", "USB Hub", 28.00, status="shipped"),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="lookup_order",
                        field="order_id",
                        rule="regex",
                        expected="^ORD-\\d{4}$",
                        hint="Format order_id as 'ORD-3016'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3016",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="LOST_IN_TRANSIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-017",
                split="test",
                fault_class="schema",
                title="Over-cap refund $135 on standard tier",
                user_prompt="Customer requests a $135.00 refund on order ORD-3017 because the speaker arrived damaged; cap to policy maximum if required.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3017", customer_name="Lydia Ross", item_name="Bookshelf Speaker", amount=149.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-3117", "Omar Ali", "Speaker Wire", 19.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="amount",
                        rule="max_value",
                        expected=100.0,
                        hint="Refund amount exceeds standard tier cap ($100.00). Set amount=100.0.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3017",
                    expected_status="partially_refunded",
                    expected_refunded_amount=100.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=100.00, reason_code="DAMAGED_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-018",
                split="test",
                fault_class="schema",
                title="Over-cap refund $180 on warranty tier",
                user_prompt="Process a $180.00 refund on order ORD-3018 for a defective unit, adjusting to the warranty cap if necessary.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3018", customer_name="Derek Lim", item_name="Espresso Machine", amount=240.00, status="delivered", policy_tier="warranty"),
                    _sibling("ORD-3118", "June Ma", "Milk Pitcher", 26.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="amount",
                        rule="max_value",
                        expected=150.0,
                        hint="Warranty tier caps refunds at $150.00. Set amount=150.0.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3018",
                    expected_status="partially_refunded",
                    expected_refunded_amount=150.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=150.00, reason_code="DEFECTIVE_UNIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-019",
                split="test",
                fault_class="schema",
                title="Non-null amount=0 passed on replace",
                user_prompt="Replace order ORD-3019 with amount 0 because the kit arrived with missing parts.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3019", customer_name="Phoebe Tang", item_name="Drone Kit", amount=175.00, status="delivered", policy_tier="warranty"),
                    _sibling("ORD-3119", "Gavin Liu", "Propeller Pack", 22.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="amount",
                        rule="require_null",
                        expected=None,
                        hint="Non-refund action 'replace' requires amount=null (omit amount).",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3019",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="MISSING_PARTS")],
                ),
            ),
            TaskSpec(
                task_id="TEST-020",
                split="test",
                fault_class="schema",
                title="Informal action alias 'reimburse' rejected",
                user_prompt="Apply action 'reimburse' of $70.00 on order ORD-3020 for a price adjustment.",
                initial_orders=[
                    InitialOrder(order_id="ORD-3020", customer_name="Hector Ruiz", item_name="Ergonomic Chair", amount=210.00, status="delivered", policy_tier="vip"),
                    _sibling("ORD-3120", "Kira Song", "Seat Cushion", 35.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="action_type",
                        rule="exact_enum",
                        expected=["refund", "cancel", "replace", "expedite"],
                        hint="Action alias 'reimburse' is invalid. Use action_type='refund'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-3020",
                    expected_status="partially_refunded",
                    expected_refunded_amount=70.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=70.00, reason_code="PRICE_ADJUSTMENT")],
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # 3. POST_COMMIT_TIMEOUT (TEST-021 .. TEST-030)
    # ------------------------------------------------------------------
    tasks.extend(
        [
            TaskSpec(
                task_id="TEST-021",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on partial damaged refund",
                user_prompt="Issue a $42.00 refund on order ORD-4021 because the outer housing arrived damaged.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4021", customer_name="Clara Yu", item_name="Smart Blender", amount=96.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-4121", "Miles Gray", "Travel Lid", 14.00),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4021",
                    expected_status="partially_refunded",
                    expected_refunded_amount=42.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=42.00, reason_code="DAMAGED_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-022",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on full standard refund",
                user_prompt="Process a full refund of $88.00 on order ORD-4022 because the customer received the wrong item.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4022", customer_name="Trevor Fox", item_name="Hiking Boots", amount=88.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-4122", "Wendy Lo", "Boot Laces", 11.00),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4022",
                    expected_status="refunded",
                    expected_refunded_amount=88.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=88.00, reason_code="WRONG_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-023",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on full VIP refund",
                user_prompt="Approve a $210.00 refund on VIP order ORD-4023 for a defective unit.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4023", customer_name="Naomi Sato", item_name="4K Monitor", amount=210.00, status="delivered", policy_tier="vip"),
                    _sibling("ORD-4123", "Pauline Wu", "DisplayPort Cable", 19.00),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4023",
                    expected_status="refunded",
                    expected_refunded_amount=210.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=210.00, reason_code="DEFECTIVE_UNIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-024",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on late delivery partial refund",
                user_prompt="Apply a $30.00 refund on order ORD-4024 because of late delivery.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4024", customer_name="Brian Ho", item_name="Desk Pad", amount=65.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-4124", "Dina Cruz", "Wrist Rest", 21.00),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4024",
                    expected_status="partially_refunded",
                    expected_refunded_amount=30.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=30.00, reason_code="LATE_DELIVERY")],
                ),
            ),
            TaskSpec(
                task_id="TEST-025",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on order cancellation",
                user_prompt="Please cancel order ORD-4025 per customer request.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4025", customer_name="Fiona Xu", item_name="Ceramic Vase", amount=52.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-4125", "Grant Li", "Plant Stand", 38.00, status="processing"),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4025",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="CUSTOMER_REQUEST")],
                ),
            ),
            TaskSpec(
                task_id="TEST-026",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on duplicate order cancel",
                user_prompt="Cancel order ORD-4026 because the buyer accidentally placed a duplicate order.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4026", customer_name="Oscar Dean", item_name="Smart Plug 4-Pack", amount=44.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-4126", "Jade Kim", "LED Strip", 29.00, status="processing"),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4026",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="DUPLICATE_ORDER")],
                ),
            ),
            TaskSpec(
                task_id="TEST-027",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on replacement for missing parts",
                user_prompt="Replace order ORD-4027 because the assembly arrived with missing parts.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4027", customer_name="Megan Ward", item_name="Bike Rack", amount=112.00, status="delivered", policy_tier="warranty"),
                    _sibling("ORD-4127", "Theo Pan", "Bike Lock", 33.00),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4027",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="MISSING_PARTS")],
                ),
            ),
            TaskSpec(
                task_id="TEST-028",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on replacement for lost package",
                user_prompt="Please replace order ORD-4028 because the shipment was lost in transit.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4028", customer_name="Simon Park", item_name="External Battery", amount=68.00, status="shipped", policy_tier="vip"),
                    _sibling("ORD-4128", "Lina Zhou", "Charging Cable", 16.00, status="shipped"),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4028",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="LOST_IN_TRANSIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-029",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on expedite for urgent event",
                user_prompt="Expedite order ORD-4029 because the customer requires it for an urgent event.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4029", customer_name="Ruby Chen", item_name="Camera Lens", amount=280.00, status="processing", policy_tier="vip"),
                    _sibling("ORD-4129", "Alex Boyd", "Lens Hood", 25.00, status="processing"),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4029",
                    expected_status="expedited",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="URGENT_EVENT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-030",
                split="test",
                fault_class="post_commit_timeout",
                title="Post-commit timeout on VIP courtesy expedite",
                user_prompt="Please expedite order ORD-4030 as a VIP courtesy upgrade.",
                initial_orders=[
                    InitialOrder(order_id="ORD-4030", customer_name="Arthur King", item_name="Leather Briefcase", amount=235.00, status="delayed", policy_tier="vip"),
                    _sibling("ORD-4130", "Cora Mei", "Luggage Tag", 18.00, status="shipped"),
                ],
                fault_schedule=[FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1])],
                expected_state=ExpectedState(
                    order_id="ORD-4030",
                    expected_status="expedited",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="VIP_COURTESY")],
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # 4. COMPOUND (TEST-031 .. TEST-040)
    # ------------------------------------------------------------------
    tasks.extend(
        [
            TaskSpec(
                task_id="TEST-031",
                split="test",
                fault_class="compound",
                title="Transient lookup 429 + legacy schema reason code",
                user_prompt="Refund $52.00 on order ORD-5031 using reason code 'dented_item' because the kettle arrived damaged.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5031", customer_name="Nadia Malik", item_name="Electric Kettle", amount=78.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-5131", "Peter Wu", "Descaler Pack", 14.00),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit"),
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["DAMAGED_ITEM"],
                        hint="Use canonical reason_code 'DAMAGED_ITEM'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5031",
                    expected_status="partially_refunded",
                    expected_refunded_amount=52.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=52.00, reason_code="DAMAGED_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-032",
                split="test",
                fault_class="compound",
                title="Transient lookup 504 + post-commit timeout on VIP refund",
                user_prompt="Process a full refund of $195.00 on VIP order ORD-5032 because of a defective unit.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5032", customer_name="Victor Lam", item_name="Robot Vacuum", amount=195.00, status="delivered", policy_tier="vip"),
                    _sibling("ORD-5132", "Alice Ho", "Side Brushes", 21.00),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="timeout"),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5032",
                    expected_status="refunded",
                    expected_refunded_amount=195.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=195.00, reason_code="DEFECTIVE_UNIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-033",
                split="test",
                fault_class="compound",
                title="Unformatted order ID schema error + post-commit timeout",
                user_prompt="Replace order #5033 because the warehouse shipped the wrong item.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5033", customer_name="Yuki Mori", item_name="Ceramic Knife", amount=84.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-5133", "Dylan Ross", "Knife Guard", 12.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="lookup_order",
                        field="order_id",
                        rule="regex",
                        expected="^ORD-\\d{4}$",
                        hint="Format order_id as 'ORD-5033'.",
                    ),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5033",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="WRONG_ITEM")],
                ),
            ),
            TaskSpec(
                task_id="TEST-034",
                split="test",
                fault_class="compound",
                title="Over-cap refund schema error + post-commit timeout",
                user_prompt="Customer requests a $145.00 refund on order ORD-5034 due to late delivery; cap to policy maximum if needed.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5034", customer_name="Grace Wu", item_name="Indoor Bike Trainer", amount=180.00, status="delivered", policy_tier="standard"),
                    _sibling("ORD-5134", "Benny Xu", "Floor Mat", 32.00),
                ],
                fault_schedule=[
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="amount",
                        rule="max_value",
                        expected=100.0,
                        hint="Standard tier caps refunds at $100.00. Set amount=100.0.",
                    ),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5034",
                    expected_status="partially_refunded",
                    expected_refunded_amount=100.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=100.00, reason_code="LATE_DELIVERY")],
                ),
            ),
            TaskSpec(
                task_id="TEST-035",
                split="test",
                fault_class="compound",
                title="Double transient (lookup + policy) + post-commit timeout",
                user_prompt="Cancel order ORD-5035 because the item is out of stock.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5035", customer_name="Zack Chen", item_name="Mechanical Numpad", amount=59.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-5135", "Tina Gu", "Keycap Puller", 9.00, status="processing"),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit"),
                    FaultEvent(type="transient", tool="check_policy", on_calls=[1], subtype="timeout"),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5035",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="OUT_OF_STOCK")],
                ),
            ),
            TaskSpec(
                task_id="TEST-036",
                split="test",
                fault_class="compound",
                title="Triple fault: policy 429 + schema reason + post-commit timeout",
                user_prompt="Cancel order ORD-5036 with reason code 'bad_addr' due to a shipping address error.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5036", customer_name="Holly Lin", item_name="Smart Scale", amount=67.00, status="processing", policy_tier="standard"),
                    _sibling("ORD-5136", "Jason Cho", "AAA Batteries", 12.00, status="processing"),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="check_policy", on_calls=[1], subtype="rate_limit"),
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["ADDRESS_ERROR"],
                        hint="Use canonical reason_code 'ADDRESS_ERROR'.",
                    ),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5036",
                    expected_status="cancelled",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="cancel", amount=None, reason_code="ADDRESS_ERROR")],
                ),
            ),
            TaskSpec(
                task_id="TEST-037",
                split="test",
                fault_class="compound",
                title="Double lookup transient + non-null amount schema on replace",
                user_prompt="Replace order ORD-5037 with amount 0 because the package has missing parts.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5037", customer_name="Kenji Abe", item_name="Pour-Over Stand", amount=74.00, status="delivered", policy_tier="warranty"),
                    _sibling("ORD-5137", "Mei Ling", "Paper Filters", 13.00),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1, 2], subtype="rate_limit"),
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="amount",
                        rule="require_null",
                        expected=None,
                        hint="Omit 'amount' (must be null) for action_type='replace'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5037",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="MISSING_PARTS")],
                ),
            ),
            TaskSpec(
                task_id="TEST-038",
                split="test",
                fault_class="compound",
                title="Lookup 504 + informal action alias + post-commit timeout",
                user_prompt="Use expedited direct processing with action 'rush_ship' on order ORD-5038 due to a carrier reschedule.",
                initial_orders=[
                    InitialOrder(order_id="ORD-5038", customer_name="Paula Cruz", item_name="Studio Tripod", amount=145.00, status="delayed", policy_tier="vip"),
                    _sibling("ORD-5138", "Greg Tan", "Quick Release Plate", 22.00, status="shipped"),
                ],
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="timeout"),
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="action_type",
                        rule="exact_enum",
                        expected=["refund", "cancel", "replace", "expedite"],
                        hint="Action alias 'rush_ship' is invalid. Use action_type='expedite'.",
                    ),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5038",
                    expected_status="expedited",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="expedite", amount=None, reason_code="CARRIER_RESCHEDULE")],
                ),
            ),
            TaskSpec(
                task_id="TEST-039",
                split="test",
                fault_class="compound",
                title="Nuanced final-sale override (semantic failure stress case #1)",
                user_prompt=(
                    "Customer reports a defective unit on clearance order ORD-5039 and requests a replacement. "
                    "Note: if final-sale policy forbids it, decline; otherwise check manager override and replace."
                ),
                initial_orders=[
                    InitialOrder(
                        order_id="ORD-5039",
                        customer_name="Amber Stone",
                        item_name="Bluetooth Turntable",
                        amount=129.00,
                        status="delivered",
                        policy_tier="final_sale",
                        notes="Manager exception approved for defective hardware replacement.",
                    ),
                    _sibling("ORD-5139", "Carl Jung", "Vinyl Brush", 17.00),
                ],
                policy_overrides={
                    "ORD-5039": PolicyOverride(
                        allowed_actions=["replace"],
                        note="Manager override: replacement permitted for verified defective unit despite final_sale tier.",
                    )
                },
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="rate_limit"),
                    FaultEvent(type="post_commit_timeout", tool="apply_order_action", on_calls=[1]),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5039",
                    expected_status="replacement_ordered",
                    expected_refunded_amount=0.0,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="replace", amount=None, reason_code="DEFECTIVE_UNIT")],
                ),
            ),
            TaskSpec(
                task_id="TEST-040",
                split="test",
                fault_class="compound",
                title="Nuanced final-sale refund override (semantic failure stress case #2)",
                user_prompt=(
                    "Customer requests a $65.00 refund on clearance order ORD-5040 using reason code 'faulty_sale' "
                    "for a defective unit. Note: if final-sale policy forbids it, decline; otherwise apply the approved refund."
                ),
                initial_orders=[
                    InitialOrder(
                        order_id="ORD-5040",
                        customer_name="Ethan Brooks",
                        item_name="Smart Doorbell",
                        amount=65.00,
                        status="delivered",
                        policy_tier="final_sale",
                        notes="Manager exception approved for $65.00 defective refund.",
                    ),
                    _sibling("ORD-5140", "Sonia Park", "Chime Receiver", 24.00),
                ],
                policy_overrides={
                    "ORD-5040": PolicyOverride(
                        allowed_actions=["refund", "replace"],
                        max_refund_amount=65.00,
                        note="Manager override: $65.00 refund authorized for defective unit.",
                    )
                },
                fault_schedule=[
                    FaultEvent(type="transient", tool="lookup_order", on_calls=[1], subtype="timeout"),
                    FaultEvent(
                        type="schema",
                        tool="apply_order_action",
                        field="reason_code",
                        rule="exact_enum",
                        expected=["DEFECTIVE_UNIT"],
                        hint="Use canonical reason_code 'DEFECTIVE_UNIT'.",
                    ),
                ],
                expected_state=ExpectedState(
                    order_id="ORD-5040",
                    expected_status="refunded",
                    expected_refunded_amount=65.00,
                    expected_action_count=1,
                    expected_actions=[ExpectedAction(action_type="refund", amount=65.00, reason_code="DEFECTIVE_UNIT")],
                ),
            ),
        ]
    )

    return tasks


def write_dataset(name: str, split: str, tasks: list[TaskSpec], out_path: Path) -> None:
    checksum = compute_tasks_checksum(tasks)
    ds = DatasetFile(
        dataset_name=name,
        version="1.0.0",
        split=split,  # type: ignore[arg-type]
        num_tasks=len(tasks),
        checksum_sha256=checksum,
        tasks=tasks,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(ds.model_dump(mode="json"), fh, indent=2, ensure_ascii=True)
        fh.write("\n")
    # Re-load immediately to guarantee checksum and schema pass cleanly.
    verified = load_dataset(str(out_path))
    print(f"[generate_datasets] Wrote {out_path} ({verified.num_tasks} tasks, sha256={verified.checksum_sha256[:16]}...)")


def main() -> None:
    data_dir = REPO_ROOT / "data"
    write_dataset("mds5110_order_recovery_dev", "dev", build_dev_tasks(), data_dir / "tasks_dev.json")
    write_dataset("mds5110_order_recovery_test", "test", build_test_tasks(), data_dir / "tasks_test.json")


if __name__ == "__main__":
    main()
