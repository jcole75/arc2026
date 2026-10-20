# ARC-AGI-2 — autoresearch-arena entry

Target: a Kaggle-submittable agent for the [ARC Prize 2026 ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
code competition.

**Goal**: top-10 leaderboard placement + paper-track writeup ($50K, due 2026-11-08).
Not chasing the unclaimed $150K @ 85% bonus.

**Deadline**: 2026-11-02 (final submission). Today is 2026-04-26.

---

## What's here

```
arc2/
├── README.md            ← you are here
├── local_eval.py        ← scoring harness (mirrors clarify_elo)
├── IMPROVEMENT_LOG.md   ← every variant attempt (hypothesis → result → verdict)
├── RECORD.md            ← curated champion timeline
├── seeds/               ← candidate `solve(task, ctx)` modules
│   ├── identity.py      ← floor baseline (predict input unchanged → 0%)
│   └── constant_zero.py ← floor baseline (predict zeros → ~0%)
├── configs/             ← yaml config files for the auto-research loop
├── data/
│   └── arc-agi-2/       ← github.com/arcprize/ARC-AGI-2 (1000 train + 120 eval)
└── upstream/
    ├── nvarc/           ← github.com/1ytic/NVARC (2025 winner, 24.03%)
    └── architects-2024/ ← github.com/da-fr/arc-prize-2024 (2024 winner, fork base)
```

## Candidate API

A candidate is a Python module exporting `solve(task, ctx)`:

```python
def solve(task: dict, ctx: dict) -> list[list[list[int]]]:
    """
    task = {
        "train": [{"input": grid, "output": grid}, ...],     # demo pairs
        "test":  [{"input": grid}, ...],                     # outputs hidden
    }
    ctx  = {"task_id": str, "device": "cuda"|"cpu", "budget_seconds": float}

    Return: list of length len(task["test"]); each entry is a list of TWO
    candidate output grids (matches the Kaggle 2-attempt scoring rule).
    """
```

## Running the eval

```bash
# smoke test (10 stratified tasks)
python3 -m arc2.local_eval --candidate arc2/seeds/identity.py --subset 10

# inner loop (30 tasks, ~10 min target on RTX 4090 once a real solver lands)
python3 -m arc2.local_eval --candidate arc2/seeds/identity.py --subset 30

# full public eval (120 tasks — pre-Kaggle gate)
python3 -m arc2.local_eval --candidate arc2/seeds/identity.py
```

Score is **mean accuracy over all test inputs** (a task with N test pairs counts as N
inputs). Each test input gets 2 attempts; either matching = 1, else 0. This matches
Kaggle's scoring exactly.

## Hardware roles

| Box | Role |
|---|---|
| Alienware (RTX 4090, 24 GB) | Primary CUDA training + Level-1 auto-research inner loop |
| 2× DGX Spark (GB10, 128 GB) | TTT prototyping, large-model inference |
| Strix Halo (Ryzen AI MAX, ROCm) | Local-LLM synthetic task generation |
| Kaggle 4× L4 / 12 h | **Eval only** — every config must fit |

GCP infra opens ~2026-11-26, **after** the deadline. So no from-scratch base-model
training locally; we fork NVARC's published Qwen3-4B checkpoint instead.

## Phase plan

| Phase | Weeks | Goal |
|---|---|---|
| **P0 — Reproduce** | 1–2 | Run NVARC baseline on Kaggle, hit ~24% on public eval |
| **P1 — Local eval gate** | 3–4 | 120-task local harness CI-correlated with Kaggle |
| **P2 — Augmentation arsenal** | 5–7 | RE-ARC + ARC-GEN + ConceptARC + Strix-Halo synthetic |
| **P3 — TTT search** | 8–14 | Auto-research over LoRA rank, TTT steps, voting, aug |
| **P4 — Submit** | 15–18 | Lock candidate, top-decile leaderboard placement |
| **P5 — Writeup** | 19–24 | MIT/CC0 release + paper draft for $50K paper award |

## Conventions (mirroring orbit_wars/)

- **`IMPROVEMENT_LOG.md`** — every variant gets one entry: hypothesis (written
  before the result), code change, eval result with CI, verdict (✅/❌/⚖️/🟡).
- **`RECORD.md`** — only champions: agents that CI-clear over the prior champion
  on the local 120-task eval gate.
- **Diverse-pool gate** — before any Kaggle submission: full public eval (120) +
  ConceptARC (160). Both must CI-clear the prior submission. **User approval
  required for every Kaggle submission** (5/day cap, real prize money on the line).

## Prior art read

- [NVARC paper (PDF in upstream)](upstream/nvarc/nvarc_2025.pdf) — Qwen3-4B + LoRA TTT + 3.2M aug
- [ARChitects 2024 paper (PDF in upstream)](upstream/architects-2024/the_architects.pdf) — masked-diffusion + TTT, the ancestor of NVARC's TTT loop
- [ARC-AGI-2 paper, arxiv 2505.11831](https://arxiv.org/abs/2505.11831) — what's different from ARC-AGI-1
