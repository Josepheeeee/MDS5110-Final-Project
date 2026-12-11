# Minimal Agent with Recovery Mechanism (MDS5110 Final Project · Track A · Brief A4)

A minimal, framework-free Python benchmark and evaluation suite studying how runtime recovery primitives (**Plain Retry**, **Typed Error Feedback**, and **Bounded Repair + Idempotency**) affect tool-use recovery rate, side-effect safety, token efficiency, and latency under a **strictly matched call budget** (`<= 6` model calls and `<= 6` tool calls per task).

## Research Question

> Under a strictly matched model-call and tool-call budget, how do **plain retries (C1)**, **typed error feedback (C2)**, and **a bounded repair policy with deterministic idempotency and read-after-timeout reconciliation (C3)** affect end-to-end recovery rate, duplicate-write side effects, and cost per successful task under injected tool faults?

## Headline Results (`deepseek-flash` / DeepSeek-V4.1-Flash, Dec. 11, 2026)

Evaluated on the frozen 40-task held-out test split (`data/tasks_test.json`, SHA-256 `9dd920ee...`) across 3 seeds (`42, 43, 44`; 360 trajectories; `temperature = 0.0`) with an independent SQLite state checker (**zero LLM-as-a-judge**):

| Policy (Budget) | Recovery (%) ↑ | Side-Effect (%) ↓ | Tokens / Succ. ↓ | Model Calls / Succ. ↓ | Wall-Clock Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C1: Plain Retry** (`<=6 / <=6`) | 95.0 ± 0.0 | 0.0 ± 0.0 | 6,027 ± 47 | 4.49 ± 0.07 | 4.01 ± 0.04 |
| **C2: Typed Error** (`<=6 / <=6`) | 95.0 ± 0.0 | 0.0 ± 0.0 | 6,133 ± 80 | 4.46 ± 0.04 | 3.92 ± 0.04 |
| **C3: Bounded Repair + Idempotent** (`<=6 / <=6`) | **100.0 ± 0.0** | **0.0 ± 0.0** | **4,003 ± 42** | **3.08 ± 0.03** | **2.90 ± 0.04** |
| *C3 Tight-Budget Stress Ablation (`<=4 / <=4`, seed 42)* | *77.5* | *0.0* | *5,437* | *4.16* | *3.09* |

**Key Takeaways:**
- **+5.0 pp recovery & −33.6% token cost:** C3 solves 40/40 held-out tasks in every seed (eliminating all `budget_exhausted` failures on `transient` faults, where C1/C2 drop to 80.0%) while cutting tokens/success by **33.6%** vs. C1 (`6,027 → 4,003`), model calls/success by **31.4%**, and latency by **27.6%**.
- **Negative efficiency result for C2 alone:** Adding verbose JSON error envelopes without harness-level execution invariants gave 0% recovery gain over C1 and +1.8% token overhead on a frontier model.
- **Tight-budget failure boundary:** Under a tighter `4/4` cap (`results/real_ablation_b4/`), C3 drops to 77.5% (e.g. `TEST-033`), exposing that speculative model-side parallel tool calls with unvalidated arguments can exhaust tight tool caps unless paired with pre-flight client validation.

## Setup & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q   # 11/11 unit & integration tests pass in <1s
```

## Reproduction Commands

### 1. Re-run Real LLM API Evaluation

```bash
cp .env.example .env
# Fill in OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL (e.g., https://api.deepseek.com/v1 & deepseek-flash)

# Full held-out evaluation (40 tasks x 3 seeds, matched budget 6/6)
python scripts/run_eval.py \
  --provider openai \
  --split test \
  --seeds 42 43 44 \
  --max-model-calls 6 \
  --max-tool-calls 6 \
  --workers 6 \
  --output-dir results/real

# Optional tight-budget stress ablation (4/4 cap, seed 42)
python scripts/run_eval.py \
  --provider openai \
  --split test \
  --seeds 42 \
  --max-model-calls 4 \
  --max-tool-calls 4 \
  --workers 6 \
  --output-dir results/real_ablation_b4

# Generate publication figures (PNG + PDF, 300 DPI)
python scripts/plot_results.py \
  --input results/real/summary.json \
  --output-dir results/real/figures
```

### 2. Zero-API Offline Poster Replay Demo

Replays (1) `TEST-008` side-by-side (`C1` fails with `budget_exhausted` at 8,093 tokens vs. `C3` succeeds in 3 model calls and 3,721 tokens) and (2) `TEST-033` honest `C3` failure under the `4/4` stress ablation:

```bash
python scripts/replay.py --traces-dir results/real/traces
# Non-interactive fast mode:
python scripts/replay.py --traces-dir results/real/traces --fast
```

### 3. Rebuild Official Poster PPTX

```bash
python scripts/build_poster.py
# Output: poster/MDS5110_TrackA4_Poster.pptx
```

### 4. Zero-Cost Mock Smoke Test

```bash
python scripts/run_eval.py --provider mock --split test --seeds 42 43 44 --output-dir results/mock_smoke
```

## Repository Layout

```text
.
├── pyproject.toml / requirements.txt / .env.example / README.md
├── src/
│   ├── models.py          # Pydantic schemas & SHA-256 dataset verification
│   ├── backend.py         # Isolated per-task SQLite order backend (3 tools)
│   ├── fault_injector.py  # Deterministic 4-class fault-injection proxy
│   ├── policies.py        # C1 / C2 / C3 matched-budget recovery policies
│   ├── agent.py           # Raw OpenAI Chat Completions loop + mock simulator
│   └── evaluator.py       # Independent SQLite state checker & multi-seed aggregator
├── data/
│   ├── tasks_dev.json     # 10 frozen dev tasks
│   └── tasks_test.json    # 40 frozen held-out test tasks (10 per fault class)
├── scripts/
│   ├── generate_datasets.py
│   ├── run_eval.py        # Multi-seed runner -> JSONL, summary.json, LaTeX tables
│   ├── plot_results.py    # 300-DPI PNG + PDF figure generator
│   ├── replay.py          # Zero-API offline poster replay demo
│   └── build_poster.py    # Populates official CUHK-SZ Poster PPTX template
├── tests/
│   └── test_environment.py
├── poster/
│   ├── course_poster_template.pptx
│   └── MDS5110_TrackA4_Poster.pptx   # Populated ready-to-export official poster
├── docs/
│   ├── POSTER_CONTENT.md             # Block-by-block poster copy
│   └── PRE_PITCH_SCRIPT.md           # 4-min + 90s bilingual pitch & 10 TA Q&As
├── report/
│   ├── main.tex / references.bib / neurips_2026.sty
│   ├── MDS5110_Overleaf_Bundle.zip   # Ready-to-upload Overleaf bundle (<=6p)
│   └── OVERLEAF_UPLOAD_GUIDE.md
└── results/
    ├── real/              # 360 deepseek-flash held-out traces, tables & figures
    ├── real_ablation_b4/  # 120 tight-budget (4/4) ablation traces & summary
    ├── real_dev/          # 30 dev sanity-check traces
    └── mock_smoke/        # Deterministic simulator smoke artifacts
```
