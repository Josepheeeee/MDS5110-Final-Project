#!/usr/bin/env python3
"""Zero-API offline terminal replay demo for the Dec 18 poster presentation.

Replays:
  (1) Side-by-side comparison on a post_commit_timeout task:
      C1 (plain_retry -> duplicate write!) vs C3 (bounded_repair_idempotent -> clean recovery, 0 side effects).
  (2) One honest failure trace where C3 fails (transparent failure analysis).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# ANSI styling (cleanly degrades if output is piped).
USE_COLOR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def _pause(seconds: float, fast: bool) -> None:
    if not fast:
        time.sleep(seconds)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _discover_seed(traces_dir: Path, requested_seed: int | None) -> int:
    if requested_seed is not None:
        return requested_seed
    candidates = sorted(traces_dir.glob("bounded_repair_idempotent_seed*.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"No trace JSONL files found in {traces_dir}. Run scripts/run_eval.py first."
        )
    stem = candidates[0].stem
    seed_str = stem.split("seed")[-1]
    return int(seed_str)


def _print_banner(title: str) -> None:
    bar = "=" * 78
    print(_c(bar, "1;36"))
    print(_c(f"  {title}", "1;36"))
    print(_c(bar, "1;36"))


def _print_trace_steps(record: dict[str, Any], label: str, fast: bool) -> None:
    ev = record["evaluation"]
    color = "1;32" if ev["success"] else "1;31"
    print(_c(f"\n--- {label} ({record['policy']}) ---", "1;33"))
    print(f"Model Calls: {ev['model_calls']}/{ev['max_model_calls']} | "
          f"Tool Calls: {ev['tool_calls']}/{ev['max_tool_calls']} | "
          f"Tokens: {ev['total_tokens']:,}")

    step_no = 0
    for item in record["trace_events"]:
        etype = item.get("event")
        if etype == "tool_call":
            step_no += 1
            status_tag = _c("OK", "32") if item.get("ok") else _c(f"FAIL ({item.get('error_type')})", "31")
            args_str = json.dumps(item.get("arguments", {}), ensure_ascii=True)
            print(f"  [Tool #{item.get('tool_call_index')}] {item['tool']}({args_str}) -> {status_tag}")
            _pause(0.18, fast)
        elif etype == "policy_auto_retry":
            print(_c(f"    -> C3 bounded auto-retry #{item['retry_number']}/{item['max_transient_retries']}", "36"))
            _pause(0.15, fast)
        elif etype == "reconciliation_lookup":
            status_tag = _c("OK", "32") if item.get("ok") else _c("FAIL", "31")
            print(_c(f"  [Reconcile Tool #{item.get('tool_call_index')}] lookup_order({item['arguments']}) -> {status_tag}", "36"))
            _pause(0.18, fast)
        elif etype == "reconciliation_resolved":
            print(_c(
                f"    -> Reconciled! Action #{item['matched_action_id']} ALREADY COMMITTED "
                f"(idempotency_key={item['idempotency_key']}). Duplicate write prevented.",
                "1;32",
            ))
            _pause(0.18, fast)
        elif etype == "semantic_decline":
            print(_c(f"  [Semantic Decision] {item['reason']}", "33"))
            _pause(0.18, fast)

    actions = record["db_snapshot"]["order_actions"]
    target_order_id = None
    for o in record["db_snapshot"]["orders"]:
        if actions and o["order_id"] == actions[0]["order_id"]:
            target_order_id = o["order_id"]
            break
    print(
        f"  Final DB State -> status='{ev['actual_status']}', "
        f"refunded=${ev['actual_refunded_amount']:.2f}, "
        f"committed_actions={ev['actual_action_count']}, "
        f"audit_rows={ev['audit_log_count']}"
    )
    if actions:
        for act in actions:
            print(
                f"    order_actions row #{act['action_id']}: {act['order_id']} | "
                f"{act['action_type']} | amount={act['amount']} | "
                f"reason={act['reason_code']} | idem={act['idempotency_key']}"
            )
    verdict = "SUCCESS (0 side effects)" if ev["success"] else f"FAILED [{ev['failure_class']}]"
    print("  Verdict: " + _c(verdict, color))
    print(f"  Reason : {ev['failure_reason']}")
    _ = target_order_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-API offline replay demo from saved evaluation traces."
    )
    parser.add_argument(
        "--traces-dir",
        type=str,
        default="results/real/traces",
        help="Path to traces directory containing <policy>_seed<N>.jsonl files.",
    )
    parser.add_argument(
        "--ablation-traces-dir",
        type=str,
        default=None,
        help="Optional tight-budget ablation traces dir for Demo 2 honest failure case if C3 hits 100%% on main traces.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed to replay (defaults to first available seed in traces-dir).",
    )
    parser.add_argument(
        "--task-id",
        type=str,
        default=None,
        help="Optional specific task_id for Demo 1 side-by-side comparison.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Disable interactive pacing delays for non-interactive runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    traces_dir = Path(args.traces_dir)
    seed = _discover_seed(traces_dir, args.seed)

    c1_path = traces_dir / f"plain_retry_seed{seed}.jsonl"
    c3_path = traces_dir / f"bounded_repair_idempotent_seed{seed}.jsonl"
    if not c1_path.exists() or not c3_path.exists():
        raise FileNotFoundError(
            f"Expected both {c1_path.name} and {c3_path.name} in {traces_dir}."
        )

    c1_by_id = {r["task_id"]: r for r in _load_jsonl(c1_path)}
    c3_by_id = {r["task_id"]: r for r in _load_jsonl(c3_path)}

    # Pick Demo 1: prioritize (a) post_commit_timeout duplicate write, then (b) any task where C1 failed and C3 succeeded, then (c) post_commit_timeout.
    demo1_id = args.task_id
    if demo1_id is None:
        for tid, r1 in c1_by_id.items():
            r3 = c3_by_id.get(tid)
            if (
                r3
                and r1["fault_class"] == "post_commit_timeout"
                and r1["evaluation"]["duplicate_write"]
                and r3["evaluation"]["success"]
            ):
                demo1_id = tid
                break
    if demo1_id is None:
        for tid, r1 in c1_by_id.items():
            r3 = c3_by_id.get(tid)
            if r3 and (not r1["evaluation"]["success"]) and r3["evaluation"]["success"]:
                demo1_id = tid
                break
    if demo1_id is None:
        demo1_id = next(
            (tid for tid, r in c1_by_id.items() if r["fault_class"] == "post_commit_timeout"),
            next(iter(c1_by_id.keys())),
        )

    r1 = c1_by_id[demo1_id]
    r3 = c3_by_id[demo1_id]
    provider_tag = f"{r3['provider']} / {r3['model']} | seed={seed}"

    _print_banner(
        f"OFFLINE POSTER REPLAY DEMO (Zero API Calls) — {provider_tag}"
    )

    print(
        _c(
            f"\n[DEMO 1] Side-by-Side Comparison: {demo1_id} "
            f"(fault_class={r1['fault_class']})",
            "1;35",
        )
    )
    print(f"Prompt: {r1['user_prompt']}")
    _pause(0.4, args.fast)

    _print_trace_steps(r1, "C1: Plain Retry (Baseline)", args.fast)
    _pause(0.4, args.fast)
    _print_trace_steps(r3, "C3: Bounded Repair + Idempotency + Reconciliation", args.fast)

    tok1 = r1["evaluation"]["total_tokens"]
    tok3 = r3["evaluation"]["total_tokens"]
    tok_delta = ((tok1 - tok3) / tok1 * 100.0) if tok1 else 0.0
    print(_c("\n>>> Side-by-Side Takeaway:", "1;36"))
    print(
        f"  C1: {'SUCCESS' if r1['evaluation']['success'] else 'FAILED (' + r1['evaluation']['failure_class'] + ')'} | "
        f"{r1['evaluation']['model_calls']}/{r1['evaluation']['max_model_calls']} model calls | {tok1:,} tokens | "
        f"duplicate_write={r1['evaluation']['duplicate_write']}.\n"
        f"  C3: {'SUCCESS' if r3['evaluation']['success'] else 'FAILED (' + r3['evaluation']['failure_class'] + ')'} | "
        f"{r3['evaluation']['model_calls']}/{r3['evaluation']['max_model_calls']} model calls | {tok3:,} tokens "
        f"({tok_delta:+.1f}% token reduction) | duplicate_write={r3['evaluation']['duplicate_write']}!"
    )

    # Pick Demo 2: Honest failure trace where C3 fails (fallback to tight-budget ablation traces if C3 hit 100% on 6/6).
    c3_fail = next((r for r in c3_by_id.values() if not r["evaluation"]["success"]), None)
    ablation_note = ""
    if c3_fail is None:
        ab_dir = Path(args.ablation_traces_dir) if args.ablation_traces_dir else (traces_dir.parent.parent / "real_ablation_b4" / "traces")
        ab_c3 = ab_dir / f"bounded_repair_idempotent_seed{seed}.jsonl"
        if ab_c3.exists():
            ab_records = _load_jsonl(ab_c3)
            c3_fail = next(
                (r for r in ab_records if (not r["evaluation"]["success"]) and r["fault_class"] == "compound"),
                next((r for r in ab_records if not r["evaluation"]["success"]), None),
            )
            ablation_note = " [Tight-Budget 4/4 Stress Ablation]"

    _pause(0.4, args.fast)
    print("\n" + "-" * 78)
    if c3_fail is not None:
        print(
            _c(
                f"\n[DEMO 2] Honest Failure Analysis — Where C3 Fails{ablation_note}: {c3_fail['task_id']} "
                f"(fault_class={c3_fail['fault_class']})",
                "1;35",
            )
        )
        print(f"Prompt: {c3_fail['user_prompt']}")
        _print_trace_steps(c3_fail, f"C3 Honest Failure Trace{ablation_note}", args.fast)
        print(_c("\n>>> Scientific Takeaway:", "1;36"))
        print(
            "  Even with harness-level bounded retries, idempotency, and reconciliation, "
            "C3 fails under tight tool caps (4/4) when unvalidated parallel tool calls or chained faults "
            "consume the shared tool budget before the final write can execute."
        )
    else:
        print(_c("\n[DEMO 2] Note: C3 succeeded on 100% of tasks in this trace set.", "33"))

    print("\n" + _c("Replay complete (zero live API calls used).", "1;32"))


if __name__ == "__main__":
    main()
