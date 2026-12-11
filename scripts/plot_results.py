#!/usr/bin/env python3
"""Generate publication-ready matplotlib figures from summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POLICIES = ["plain_retry", "typed_error", "bounded_repair_idempotent"]
POLICY_DISPLAY = {
    "plain_retry": "C1: Plain Retry",
    "typed_error": "C2: Typed Error",
    "bounded_repair_idempotent": "C3: Bounded Repair + Idem.",
}
# Colorblind-safe publication palette (Okabe-Ito inspired).
POLICY_COLORS = {
    "plain_retry": "#D55E00",
    "typed_error": "#0072B2",
    "bounded_repair_idempotent": "#009E73",
}
FAULT_ORDER = ["transient", "schema", "post_commit_timeout", "compound"]
FAULT_LABELS = ["Transient", "Schema", "Post-Commit\nTimeout", "Compound", "Overall"]

FAILURE_ORDER = [
    "success",
    "duplicate_write",
    "schema_unrepaired",
    "budget_exhausted",
    "semantic_error",
    "wrong_state",
]
FAILURE_LABELS = {
    "success": "Success",
    "duplicate_write": "Duplicate Write",
    "schema_unrepaired": "Schema Unrepaired",
    "budget_exhausted": "Budget Exhausted",
    "semantic_error": "Semantic Error",
    "wrong_state": "Wrong State",
}
FAILURE_COLORS = {
    "success": "#009E73",
    "duplicate_write": "#D55E00",
    "schema_unrepaired": "#E69F00",
    "budget_exhausted": "#CC79A7",
    "semantic_error": "#56B4E9",
    "wrong_state": "#999999",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def plot_fig1(summary: dict[str, Any], out_dir: Path) -> None:
    """Figure 1: Recovery Rate and Side-Effect Rate (or Model Calls if 0% SE) by Fault Class."""
    policies = [p for p in POLICIES if p in summary["overall"]]
    max_se = max(
        summary["overall"][p]["side_effect_rate"]["mean"] for p in policies
    )
    use_model_calls_panel = max_se == 0.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 4.45), sharey=not use_model_calls_panel
    )

    x = np.arange(len(FAULT_LABELS))
    step = 0.285
    bar_w = 0.245
    offsets = np.linspace(-step, step, len(policies))

    for idx, policy in enumerate(policies):
        rec_means, rec_stds = [], []
        p2_means, p2_stds = [], []

        for fc in FAULT_ORDER:
            st = summary["by_fault_class"][policy][fc]
            rec_means.append(st["recovery_rate"]["mean"] * 100.0)
            rec_stds.append(st["recovery_rate"]["std"] * 100.0)
            if use_model_calls_panel:
                p2_means.append(st["mean_model_calls"]["mean"])
                p2_stds.append(st["mean_model_calls"]["std"])
            else:
                p2_means.append(st["side_effect_rate"]["mean"] * 100.0)
                p2_stds.append(st["side_effect_rate"]["std"] * 100.0)

        ov = summary["overall"][policy]
        rec_means.append(ov["recovery_rate"]["mean"] * 100.0)
        rec_stds.append(ov["recovery_rate"]["std"] * 100.0)
        if use_model_calls_panel:
            p2_means.append(ov["mean_model_calls"]["mean"])
            p2_stds.append(ov["mean_model_calls"]["std"])
        else:
            p2_means.append(ov["side_effect_rate"]["mean"] * 100.0)
            p2_stds.append(ov["side_effect_rate"]["std"] * 100.0)

        bars1 = ax1.bar(
            x + offsets[idx],
            rec_means,
            width=bar_w,
            yerr=rec_stds,
            capsize=2.8,
            color=POLICY_COLORS[policy],
            edgecolor="white",
            linewidth=0.6,
            label=POLICY_DISPLAY[policy],
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for bar, m, s in zip(bars1, rec_means, rec_stds):
            y_pos = min(m + s + 1.8, 108.5)
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{m:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                color="#222222",
            )

        bars2 = ax2.bar(
            x + offsets[idx],
            p2_means,
            width=bar_w,
            yerr=p2_stds,
            capsize=2.8,
            color=POLICY_COLORS[policy],
            edgecolor="white",
            linewidth=0.6,
            label=POLICY_DISPLAY[policy],
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for bar, m, s in zip(bars2, p2_means, p2_stds):
            if use_model_calls_panel:
                y_pos = m + s + 0.14
                lbl = f"{m:.2f}"
            else:
                y_pos = min(m + s + 1.8, 108.5)
                lbl = f"{m:.0f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax1.set_title("(a) End-to-End Recovery Rate (Higher is Better)", pad=8)
    ax1.set_ylabel("Recovery Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(FAULT_LABELS)
    ax1.set_ylim(0, 115)
    ax1.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0)

    if use_model_calls_panel:
        ax2.set_title("(b) Mean Model Calls per Task (Lower is Better; 0% Side Effects)", pad=8)
        ax2.set_ylabel("Model Calls per Task (Cap = 6)")
        ax2.set_ylim(0, summary["budget"]["max_model_calls"] + 0.75)
        ax2.axhline(
            summary["budget"]["max_model_calls"],
            color="#AA3333",
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
        )
    else:
        ax2.set_title("(b) Duplicate-Write / Side-Effect Rate (Lower is Better)", pad=8)
        ax2.set_ylim(0, 115)
    ax2.set_xticks(x)
    ax2.set_xticklabels(FAULT_LABELS)
    ax2.axvline(3.5, color="#888888", linestyle=":", linewidth=1.0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=len(policies),
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    subtitle = (
        f"Model: {summary['model']} (T=0.0) | "
        f"Split: {summary['split']} ({summary['num_tasks']} tasks, seeds={summary['seeds']}) | "
        f"Matched Budget: <= {summary['budget']['max_model_calls']} model / {summary['budget']['max_tool_calls']} tool calls"
    )
    if summary.get("is_mock"):
        subtitle += " [Mock Smoke Run]"
    fig.text(0.5, 0.005, subtitle, ha="center", va="bottom", fontsize=8.4, color="#555555")

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.90))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_recovery_and_side_effects.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2(summary: dict[str, Any], out_dir: Path) -> None:
    """Figure 2: Cost-Reliability Frontier (Tokens/Success vs Recovery) + Failure Mode Breakdown."""
    policies = [p for p in POLICIES if p in summary["overall"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.35), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Tokens per Success vs Recovery Rate (with per-seed scatter + mean +/- std).
    xs_all, ys_all = [], []
    for policy in policies:
        ov = summary["overall"][policy]
        tps_m = ov["tokens_per_success"]["mean"]
        tps_s = ov["tokens_per_success"]["std"] or 0.0
        rec_m = ov["recovery_rate"]["mean"] * 100.0
        rec_s = ov["recovery_rate"]["std"] * 100.0
        se_m = ov["side_effect_rate"]["mean"] * 100.0

        if tps_m is None:
            continue
        xs_all.append(tps_m)
        ys_all.append(rec_m)

        # Plot individual seeds faintly.
        for seed_str, sm in summary["per_seed"][policy].items():
            if sm["tokens_per_success"] is not None:
                ax1.scatter(
                    sm["tokens_per_success"],
                    sm["recovery_rate"] * 100.0,
                    color=POLICY_COLORS[policy],
                    alpha=0.28,
                    s=36,
                    zorder=2,
                )

        ax1.errorbar(
            tps_m,
            rec_m,
            xerr=tps_s,
            yerr=rec_s,
            fmt="o",
            markersize=10,
            color=POLICY_COLORS[policy],
            ecolor=POLICY_COLORS[policy],
            elinewidth=1.6,
            capsize=4,
            label=POLICY_DISPLAY[policy],
            zorder=4,
        )

        # Position label cleanly to avoid any box overlap across policies or title.
        if policy == "bounded_repair_idempotent":
            dx, dy, ha, va = -6, -30, "center", "top"
        elif policy == "typed_error":
            dx, dy, ha, va = 10, -32, "center", "top"
        else:
            dx, dy, ha, va = -10, 16, "right", "bottom"

        ax1.annotate(
            f"{POLICY_DISPLAY[policy].split(':')[0]}\n"
            f"{rec_m:.1f}% rec | {se_m:.1f}% SE\n"
            f"{tps_m:,.0f} tok/succ",
            xy=(tps_m, rec_m),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": POLICY_COLORS[policy], "alpha": 0.96},
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.9},
            zorder=5,
        )

    ax1.set_title("(a) Cost vs. Recovery Frontier (Upper-Left is Better)")
    ax1.set_xlabel("Tokens per Successful Task (Lower is Cheaper)")
    ax1.set_ylabel("Recovery Rate (%)")
    if ys_all and min(ys_all) >= 75.0:
        ax1.set_ylim(78, 106)
    else:
        ax1.set_ylim(0, 114)
    if xs_all:
        x_min = min(xs_all) * 0.78
        x_max = max(xs_all) * 1.15
        ax1.set_xlim(max(0.0, x_min), x_max)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # Panel (b): 100% Stacked horizontal bar chart of failure classes.
    y_pos = np.arange(len(policies))
    left = np.zeros(len(policies))

    totals = [
        sum(summary["overall"][p]["failure_breakdown_total"].values()) or 1
        for p in policies
    ]
    for fc in FAILURE_ORDER:
        pcts = [
            (summary["overall"][p]["failure_breakdown_total"].get(fc, 0) / totals[i]) * 100.0
            for i, p in enumerate(policies)
        ]
        if max(pcts) <= 0.0:
            continue
        bars = ax2.barh(
            y_pos,
            pcts,
            left=left,
            height=0.52,
            color=FAILURE_COLORS[fc],
            edgecolor="white",
            linewidth=0.8,
            label=FAILURE_LABELS[fc],
        )
        for i, (bar, pct) in enumerate(zip(bars, pcts)):
            if pct >= 8.0:
                ax2.text(
                    left[i] + pct / 2.0,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{pct:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if fc in ("success", "duplicate_write", "budget_exhausted") else "#111111",
                    fontweight="bold",
                )
        left += np.array(pcts)

    ax2.set_title("(b) Outcome & Failure Mode Breakdown Across All Runs")
    ax2.set_xlabel("Share of Task Runs (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([POLICY_DISPLAY[p] for p in policies])
    ax2.set_xlim(0, 100)
    ax2.invert_yaxis()
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.4,
    )

    subtitle = (
        f"Model: {summary['model']} (T=0.0) | "
        f"Split: {summary['split']} ({summary['num_tasks']} tasks x {len(summary['seeds'])} seeds = {summary['num_tasks']*len(summary['seeds'])*len(policies)} runs)"
    )
    if summary.get("is_mock"):
        subtitle += " [Mock Smoke Run]"
    fig.text(0.5, 0.005, subtitle, ha="center", va="bottom", fontsize=8.5, color="#555555")

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.98))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_cost_vs_recovery.{ext}", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot publication-ready figures from summary.json."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to summary.json generated by scripts/run_eval.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write PNG and PDF figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.input, "r", encoding="utf-8") as fh:
        summary = json.load(fh)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _configure_style()
    plot_fig1(summary, out_dir)
    plot_fig2(summary, out_dir)

    print(f"[plot_results] Generated figures in {out_dir}:")
    for name in (
        "fig1_recovery_and_side_effects.png",
        "fig1_recovery_and_side_effects.pdf",
        "fig2_cost_vs_recovery.png",
        "fig2_cost_vs_recovery.pdf",
    ):
        print(f"  - {out_dir / name}")


if __name__ == "__main__":
    main()
