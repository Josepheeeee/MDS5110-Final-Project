#!/usr/bin/env python3
"""Build a clean architecture diagram PNG and populate the official CUHK-SZ Poster PPTX template.

Preserves the official CUHK-SZ poster color palette and typography:
- Purple top/bottom banners (#7030A0) with white 21pt Arial bold text
- White title/author header with dark Times New Roman (27pt bold / 20pt)
- Warm yellow section banners (#F3E8AA) with orange (#E67A0F) 20pt Arial bold headings
- Body & table copy in Times New Roman (14-18.5pt, legible at A2 print size 42.0 x 59.4 cm)
- Figure captions in Gill Sans (17.5pt bold)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent

# Official CUHK-SZ poster palette (extracted directly from course_poster_template.pptx)
CUHK_PURPLE = (112, 48, 160)   # #7030A0
CUHK_ORANGE = (230, 122, 15)   # #E67A0F
INK_DARK = (24, 24, 24)
INK_BODY = (32, 32, 32)
WHITE = (255, 255, 255)
GREEN_TEXT = (0, 110, 75)


def generate_architecture_diagram(out_path: Path) -> None:
    """Render a crisp publication-style harness architecture diagram for the poster."""
    plt.rcParams["font.family"] = "DejaVu Serif"
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h - 0.26, title,
            ha="center", va="top", fontsize=10.2, fontweight="bold", color="#1A1A1A",
        )
        ax.text(
            x + w / 2, y + h / 2 - 0.16, body,
            ha="center", va="center", fontsize=8.6, color="#242424", linespacing=1.30,
        )

    box(0.15, 2.35, 1.88, 1.68, "1. Frozen Tasks", "40 Held-Out Tasks\n(4 Fault Classes x 10)\n3 Seeds: 42, 43, 44\ndeepseek-flash (T=0)", "#F5F2F9", "#7030A0")
    box(2.38, 2.35, 2.02, 1.68, "2. Minimal Loop", "Raw Chat Completions\n(No Agent Framework)\nMatched Budget:\n<=6 Model / <=6 Tool", "#EEF5FC", "#0072B2")
    box(4.75, 2.35, 2.55, 1.68, "3. Recovery Harness", "C1: Plain Retry (Raw)\nC2: Typed JSON Envelope\nC3: Bounded Retry (<=2)\n+ Idem Key + Reconcile", "#EAF7F1", "#009E73")
    box(7.65, 2.35, 2.70, 1.68, "4. Fault Proxy & SQLite", "Deterministic Faults:\n429 / 504 / Schema /\nPost-Commit Timeout\nIsolated DB + Audit Log", "#FFF6EB", "#E67A0F")

    box(1.65, 0.22, 4.35, 1.48, "5. Independent SQLite State Checker", "Zero LLM-as-a-Judge: Exact Post-Condition & Audit Check\nRecovery (%) | Side-Effects (%) | Tokens/Success | Latency", "#F5F2F9", "#7030A0")
    box(6.35, 0.22, 4.00, 1.48, "6. Reproducible Traces & Offline Replay", "360 Main + 120 Tight-Budget (4/4) JSONL Traces\nOne-Command Replay: scripts/replay.py (Zero API)", "#F6F7FA", "#4A607A")

    arrow_kw = dict(arrowstyle="-|>", color="#2B2B2B", lw=1.8, mutation_scale=13)
    ax.annotate("", xy=(2.25, 3.19), xytext=(2.14, 3.19), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.62, 3.19), xytext=(4.51, 3.19), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.52, 3.19), xytext=(7.41, 3.19), arrowprops=arrow_kw)
    # Clean orthogonal elbow connector through open channel (y=2.03) from Box 4 to Box 5
    ax.plot([9.00, 9.00, 3.82], [2.23, 2.03, 2.03], color="#2B2B2B", lw=1.8, solid_joinstyle="round")
    ax.annotate("", xy=(3.82, 1.83), xytext=(3.82, 2.04), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.23, 0.96), xytext=(6.11, 0.96), arrowprops=arrow_kw)

    fig.tight_layout(pad=0.15)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _set_text(
    shape,
    text: str,
    font_name: str = "Times New Roman",
    font_size: float = 17,
    bold: bool = False,
    color: tuple[int, int, int] = INK_DARK,
    align=PP_ALIGN.LEFT,
    space_after: float = 3,
    vertical_anchor=MSO_ANCHOR.MIDDLE,
) -> None:
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = vertical_anchor
    for idx, para_text in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        run = p.add_run()
        run.text = para_text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = RGBColor(*color)


def _set_author_block(shape) -> None:
    """Populate author metadata matching the official template's bold-label + regular-value style."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP

    lines = [
        [("Author: ", True), ("Qingtian Yi     |     ", False), ("Student ID: ", True), ("226040357     |     ", False), ("Course: ", True), ("MDS5110 (Fall 2026)", False)],
        [("Email: ", True), ("226040357@link.cuhk.edu.cn     |     ", False), ("Code: ", True), ("github.com/Josepheeeee/MDS5110-Final-Project", False)],
    ]
    for idx, segments in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(3)
        p.space_after = Pt(4)
        for text, is_bold in segments:
            r = p.add_run()
            r.text = text
            r.font.name = "Times New Roman"
            r.font.size = Pt(20)
            r.font.bold = is_bold
            r.font.color.rgb = RGBColor(*INK_DARK)


def _set_rich_bullets(
    shape,
    sections: list[tuple[str, list[tuple[str, str]]]],
    title_size: float = 18.5,
    body_size: float = 16.5,
    space_before: float = 7,
    space_after: float = 3,
) -> None:
    """Render bold-headed bullets in Times New Roman with CUHK-SZ purple section subheaders."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    first = True
    for heading, bullets in sections:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_before = Pt(0 if p is tf.paragraphs[0] else space_before)
        p.space_after = Pt(3)
        r = p.add_run()
        r.text = heading
        r.font.name = "Times New Roman"
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(*CUHK_PURPLE)

        for lead, body in bullets:
            pb = tf.add_paragraph()
            pb.space_after = Pt(space_after)
            if lead:
                rl = pb.add_run()
                rl.text = f"• {lead} "
                rl.font.name = "Times New Roman"
                rl.font.size = Pt(body_size)
                rl.font.bold = True
                rl.font.color.rgb = RGBColor(*INK_DARK)
                rb = pb.add_run()
                rb.text = body
            else:
                rb = pb.add_run()
                rb.text = f"• {body}"
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(body_size)
            rb.font.bold = False
            rb.font.color.rgb = RGBColor(*INK_BODY)


def build_poster(regen_matplotlib_arch: bool = False) -> Path:
    summary = json.loads((REPO_ROOT / "results/real/summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((REPO_ROOT / "results/real_ablation_b4/summary.json").read_text(encoding="utf-8"))

    arch_png = REPO_ROOT / "results/real/figures/fig0_architecture.png"
    fig1_png = REPO_ROOT / "results/real/figures/fig1_recovery_and_side_effects.png"
    fig2_png = REPO_ROOT / "results/real/figures/fig2_cost_vs_recovery.png"
    if regen_matplotlib_arch or not arch_png.exists():
        generate_architecture_diagram(arch_png)

    template_path = REPO_ROOT / "poster/course_poster_template.pptx"
    out_pptx = REPO_ROOT / "poster/MDS5110_TrackA4_Poster.pptx"
    prs = Presentation(str(template_path))
    slide = prs.slides[0]
    shapes = list(slide.shapes)

    # 1. Top purple bar & bottom purple footer (exact template style: Arial bold white + right padding)
    _set_text(
        shapes[2],
        "MDS5110  Natural Language Processing · Track A (Brief A4)   ",
        font_name="Arial", font_size=20, bold=True, color=WHITE, align=PP_ALIGN.RIGHT, space_after=0,
    )
    _set_text(
        shapes[3],
        "NLP Course of CUHK-SZ · Fall 2026   ",
        font_name="Arial", font_size=18, bold=True, color=WHITE, align=PP_ALIGN.RIGHT, space_after=0,
    )

    # 2. Title & Author block on white header (dark Times New Roman, generous vertical separation)
    shapes[5].left, shapes[5].top, shapes[5].width, shapes[5].height = Inches(0.40), Inches(0.62), Inches(15.77), Inches(1.02)
    _set_text(
        shapes[5],
        "Bounded Repair and Idempotency for Fault-Tolerant Tool-Using Agents\nUnder a Matched Call Budget",
        font_name="Times New Roman", font_size=26, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER, space_after=2,
    )
    shapes[6].left, shapes[6].top, shapes[6].width, shapes[6].height = Inches(0.40), Inches(1.70), Inches(15.77), Inches(1.06)
    _set_author_block(shapes[6])

    # 3. Left Column — Block 1: Introduction & Research Question
    _set_text(
        shapes[9],
        "1. Introduction & Research Question",
        font_name="Arial", font_size=20, bold=True, color=CUHK_ORANGE, align=PP_ALIGN.LEFT, space_after=0,
    )
    _set_rich_bullets(
        shapes[10],
        [
            ("Motivation", [
                ("Real APIs fail routinely:", "Tool-using agents face transient 429/504 errors, schema rejections, and ambiguous post-commit timeouts (write commits, response times out)."),
                ("Naive retry is costly:", "Returning every glitch to the LLM wastes reasoning turns, inflates token spend, and exhausts fixed call budgets."),
            ]),
            ("Research Question (Track A · Brief A4)", [
                ("", "Under a strictly matched budget (<=6 model calls, <=6 tool calls), how do Plain Retry (C1), Typed Error Feedback (C2), and Bounded Repair + Idempotency (C3) impact recovery rate, side-effect safety, and cost per success?"),
            ]),
            ("Controlled Benchmark & Independent Verification", [
                ("Framework-free loop:", "Raw Chat Completions over an isolated per-task SQLite backend (lookup_order, check_policy, apply_order_action)."),
                ("Frozen held-out split:", "40 test tasks (4 fault classes x 10) evaluated on deepseek-flash (T=0.0) across 3 seeds (360 main + 120 tight-budget 4/4 runs)."),
                ("Zero LLM-as-a-Judge:", "Deterministic SQLite post-condition & audit_log verifier."),
            ]),
            ("Headline Findings", [
                ("100.0% recovery at -33.6% cost:", "C3 solves 40/40 tasks in every seed (vs. 95.0% C1/C2), cutting tokens/success from 6,027 to 4,003 and latency by 27.6%."),
                ("Nuanced negative finding:", "Typed JSON errors alone (C2) give 0% recovery gain over C1 (+1.8% tokens) on a frontier model; harness invariants drive the gain."),
            ]),
        ],
        title_size=18.5,
        body_size=16.5,
        space_before=8,
        space_after=4,
    )

    # 4. Left Column — Block 2: Quantitative Results, Trace Contrast & Honest Failure
    _set_text(
        shapes[25],
        "2. Quantitative Results, Traces & Failure Analysis",
        font_name="Arial", font_size=20, bold=True, color=CUHK_ORANGE, align=PP_ALIGN.LEFT, space_after=0,
    )
    _set_text(shapes[0], "", font_name="Times New Roman", font_size=10)

    # Remove old template sample pictures/tables/QR labels
    to_remove = [shapes[20], shapes[21], shapes[22], shapes[26], shapes[27], shapes[28], shapes[29], shapes[30], shapes[31]]
    for sh in to_remove:
        sp = sh._element
        sp.getparent().remove(sp)

    # Main 3-condition table + 4/4 ablation row (Times New Roman 14pt)
    c1 = summary["overall"]["plain_retry"]
    c2 = summary["overall"]["typed_error"]
    c3 = summary["overall"]["bounded_repair_idempotent"]
    c3_b4 = ablation["overall"]["bounded_repair_idempotent"]

    tbl_shape = slide.shapes.add_table(5, 6, Inches(0.32), Inches(13.50), Inches(7.78), Inches(2.90))
    tbl = tbl_shape.table
    col_widths = [Inches(2.38), Inches(1.10), Inches(1.00), Inches(1.16), Inches(1.07), Inches(1.07)]
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = w

    headers = ["Policy (Cap)", "Rec. (%) ↑", "Side-Eff ↓", "Tok/Succ ↓", "Calls/Succ", "Lat. (s)"]
    data_rows = [
        [
            "C1: Plain Retry (6/6)",
            f"{c1['recovery_rate']['mean']*100:.1f}±{c1['recovery_rate']['std']*100:.1f}",
            f"{c1['side_effect_rate']['mean']*100:.1f}%",
            f"{c1['tokens_per_success']['mean']:,.0f}",
            f"{c1['model_calls_per_success']['mean']:.2f}",
            f"{c1['mean_wall_clock_s']['mean']:.2f}",
        ],
        [
            "C2: Typed Error (6/6)",
            f"{c2['recovery_rate']['mean']*100:.1f}±{c2['recovery_rate']['std']*100:.1f}",
            f"{c2['side_effect_rate']['mean']*100:.1f}%",
            f"{c2['tokens_per_success']['mean']:,.0f}",
            f"{c2['model_calls_per_success']['mean']:.2f}",
            f"{c2['mean_wall_clock_s']['mean']:.2f}",
        ],
        [
            "C3: Bounded+Idem (6/6)",
            f"{c3['recovery_rate']['mean']*100:.1f}±{c3['recovery_rate']['std']*100:.1f}",
            f"{c3['side_effect_rate']['mean']*100:.1f}%",
            f"{c3['tokens_per_success']['mean']:,.0f}",
            f"{c3['model_calls_per_success']['mean']:.2f}",
            f"{c3['mean_wall_clock_s']['mean']:.2f}",
        ],
        [
            "C3 Stress Ablation (4/4)",
            f"{c3_b4['recovery_rate']['mean']*100:.1f}%",
            "0.0%",
            f"{c3_b4['tokens_per_success']['mean']:,.0f}",
            f"{c3_b4['model_calls_per_success']['mean']:.2f}",
            f"{c3_b4['mean_wall_clock_s']['mean']:.2f}",
        ],
    ]

    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(*CUHK_PURPLE)
        _set_text(
            cell, h, font_name="Times New Roman", font_size=13.5, bold=True, color=WHITE,
            align=PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT, space_after=0,
        )

    for r_idx, row_vals in enumerate(data_rows, start=1):
        bg = (234, 247, 241) if r_idx == 3 else ((255, 246, 235) if r_idx == 4 else (248, 248, 252))
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(*bg)
            _set_text(
                cell, val, font_name="Times New Roman", font_size=13.5, bold=(r_idx == 3),
                color=GREEN_TEXT if r_idx == 3 else INK_DARK,
                align=PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT, space_after=0,
            )

    trace_box = slide.shapes.add_textbox(Inches(0.32), Inches(16.62), Inches(7.78), Inches(6.10))
    _set_rich_bullets(
        trace_box,
        [
            ("Success Contrast · TEST-008 (Transient 429 + 504)", [
                ("C1 FAILED (budget_exhausted):", "6/6 model calls, 8,093 tokens. After 504 on apply_order_action, raw error forces cautious lookup_order on call #6, exhausting the budget."),
                ("C3 SUCCESS (-54.0% tokens):", "3/6 model calls, 3,721 tokens. Harness absorbs bounded retries inside 1 turn and commits with idempotency_key."),
            ]),
            ("Post-Commit Timeout · TEST-021", [
                ("", "C1 spends 4 calls (5,286 tok) to verify state; C3 reconciles via lookup_order inside the harness in 3 calls (3,893 tok, -26.4%)."),
            ]),
            ("Honest Failure & Limitation · TEST-033 (4/4 Stress Cap)", [
                ("Failure mode:", "Under a 4-tool cap, C3 drops to 77.5% (vs. 80.0% C2): model fires 2 parallel unvalidated calls ('5033') on turn 1, burning 2/4 tool calls early."),
                ("Limitation:", "Synthetic ACID SQLite backend vs. eventually consistent APIs; single frontier model tested. Offline replay: python scripts/replay.py."),
            ]),
        ],
        title_size=17,
        body_size=15,
        space_before=7,
        space_after=3,
    )

    # 5. Right Column — Block 3: Methodology & PaperBanana Architecture Diagram
    _set_text(
        shapes[11],
        "3. Methodology: Minimal Harness & Three Policies",
        font_name="Arial", font_size=20, bold=True, color=CUHK_ORANGE, align=PP_ALIGN.LEFT, space_after=0,
    )
    slide.shapes.add_picture(str(arch_png), Inches(8.60), Inches(3.92), width=Inches(7.55))
    fig1_cap = slide.shapes.add_textbox(Inches(8.50), Inches(8.01), Inches(7.70), Inches(0.36))
    _set_text(
        fig1_cap,
        "Fig. 1: System Architecture & Controlled Recovery Middleware",
        font_name="Gill Sans", font_size=16, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER, space_after=0,
    )

    shapes[12].left, shapes[12].top, shapes[12].width, shapes[12].height = Inches(8.44), Inches(8.40), Inches(7.87), Inches(6.24)
    _set_rich_bullets(
        shapes[12],
        [
            ("Controlled Comparison (Middleware Only Varies)", [
                ("Fixed across all runs:", "Identical model (deepseek-flash, T=0.0), system prompt, tool schemas, and matched budget (<=6 model calls, <=6 tool calls)."),
                ("C1 · Plain Retry:", "Returns raw error string to the LLM; every retry costs a reasoning turn; no idempotency or reconciliation."),
                ("C2 · Typed Error Feedback:", "Returns a 5-key structured JSON error envelope (error_type, retryable, invalid_fields, expected_schema, hint); no harness auto-retry."),
                ("C3 · Bounded Repair + Idempotency:", "Combines typed JSON errors with (i) bounded transient auto-retry (<=2/fault, charged to the shared tool cap), (ii) SHA-256 idempotency_key deduplication in SQLite, and (iii) read-after-timeout lookup_order reconciliation."),
            ]),
            ("Four Deterministic Fault Classes (10 Tasks Each)", [
                ("Transient (429/504)", "pre-execution failure;"),
                ("Schema", "malformed IDs / enums / amounts;"),
                ("Post-Commit Timeout", "commits to SQLite then raises 504;"),
                ("Compound", "chained multi-fault scenarios."),
            ]),
        ],
        title_size=17.5,
        body_size=15.5,
        space_before=6,
        space_after=3,
    )

    # 6. Right Column — Block 4: Experimental Figures (Gill Sans captions matching template)
    _set_text(
        shapes[19],
        "4. Experimental Figures & Analysis",
        font_name="Arial", font_size=20, bold=True, color=CUHK_ORANGE, align=PP_ALIGN.LEFT, space_after=0,
    )
    _set_text(shapes[1], "", font_name="Times New Roman", font_size=10)

    shapes[23].left, shapes[23].top, shapes[23].width, shapes[23].height = Inches(8.50), Inches(15.60), Inches(7.70), Inches(0.42)
    _set_text(
        shapes[23],
        "Fig. 2: Per-Fault Recovery Rate (%) & Model Calls (3 Seeds)",
        font_name="Gill Sans", font_size=16.5, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER, space_after=0,
    )
    slide.shapes.add_picture(str(fig1_png), Inches(8.55), Inches(16.06), width=Inches(7.60))

    shapes[24].left, shapes[24].top, shapes[24].width, shapes[24].height = Inches(8.50), Inches(19.16), Inches(7.70), Inches(0.42)
    _set_text(
        shapes[24],
        "Fig. 3: Cost–Recovery Frontier & Run Outcomes (360 Runs)",
        font_name="Gill Sans", font_size=16.5, bold=True, color=INK_DARK, align=PP_ALIGN.CENTER, space_after=0,
    )
    slide.shapes.add_picture(str(fig2_png), Inches(8.55), Inches(19.62), width=Inches(7.60))

    prs.save(str(out_pptx))
    print(f"[build_poster] Saved populated official poster to: {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    build_poster()
