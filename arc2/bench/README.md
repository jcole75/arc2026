# ARC-AGI-2 local arena (`arc2/bench/`)

The infrastructure that makes "5 candidates per day" possible without
burning Kaggle daily-submit quota.

## What it is

- **A tiered local benchmark** with statistical CIs that justify promote /
  abandon decisions per tier
- **A patch-based candidate spec** — each candidate is a single ~30-line
  Python file describing what changes vs the current champion
- **A runner** that materialises a workdir, applies patches, executes TTT
  + decode, scores, and reports paired-vs-champion deltas

## Eval tiers

| Tier | Tasks | Composition | 4090 wall | H100 wall | Use |
|---|---|---|---|---|---|
| T0 | 4 | NVARC dev | ~30 m | ~12 m | crash check |
| T1 | 30 | every-4th stratified | ~2.25 h | ~0.9 h | broad coverage |
| **T1H** | **30** | **25 currently-wrong + 5 sentinels** | **~2.25 h** | **~0.9 h** | **default daily — 5× higher signal-to-noise** |
| T2 | 120 | full public eval | ~8.45 h | ~3.4 h | promote to T3 |
| T3 | ~280 | T2 + ConceptARC | ~21 h | ~8 h | submit gate |

**Why T1H is the default**: champion baseline is 51/157. Improvement can ONLY
come from flipping currently-wrong puzzles. Random-stratified T1 wastes ~37/120
slots on already-correct puzzles where a candidate can only stay-right or
regress. T1H allocates 25 slots to wrong tasks (gain probes) and 5 to
right tasks (regression sentinels). For a +2-correct gain, T1H gives ~3.8pp
absolute signal vs ~2.5pp on T1 — same 30-task wall budget, much sharper read.

T1H is recomputed lazily on first use from `arc2/data/_kaggle_inference_outputs/`
(champion's outputs). To rebuild:
```bash
python3 -m arc2.bench.eval_sets   # prints T1H picks + difficulty split
```

## Daily flow under the **4 h/day H100 budget**

Per-task wall calibration (vanilla `runner/`, 4.5 min/task NVARC-eval avg):

| Tier | Tasks | 4090 | H100 |
|---|---|---|---|
| T0 | 4 | ~30 min | ~12 min |
| T1 | 30 | ~2.25 h | ~0.9 h |
| T2 | 120 | ~8.45 h | ~3.4 h |

Daily H100 budget split (4 h):
- **Option A — fast sweeps**: 4 T1 candidates × 0.9h = 3.6h (best for early-week iteration when T1 deltas drive prioritisation)
- **Option B — promotion**: 1 T2 run (3.4h) (best for confirming a leading T1 winner)

Daily 4090 (~24 h available):
- ~10 T1 candidates / day
- OR 1 overnight T2 (8h) + 4 T1 in remaining 16h

**Daily flow**:
1. **Morning**: review last night's T1+T2 results, draft 5 candidate files
2. **Day**: 4090 runs T1 sweeps continuously; H100 runs Option A or B
3. **Evening**: best T1 of the day → T2 promotion overnight (4090)
4. **Next morning**: T2 confirms → T3 gate (when ConceptARC plumbed) → Kaggle submit (with explicit user approval)

## Candidate file format

Each candidate is `arc2/bench/candidates/<name>.py` with:

```python
NAME = "c01_more_augs"
DESCRIPTION = "Bump augmentation count 16 → 24"
HYPOTHESIS = "More votes per task → quieter aggregation → +0.5-1.5 pp"
EXPECTED_GAIN_PP = 1.0
HARDWARE = "4090"        # '4090' | 'h100' | 'spark'
EVAL_TIER = "T1H"        # 'T0' | 'T1' | 'T1H' | 'T2' | 'T3'
SUBMITTABLE = True       # default True; set False for H100-only research

PATCHES = [
    ("eval_ds = puzzle_ds_multi.augment(n=2, seed=2)",
     "eval_ds = puzzle_ds_multi.augment(n=3, seed=2)"),
]
```

**SUBMITTABLE = False** marks a candidate that won't fit on 4× L4 / 23 GB per
rank (Kaggle rerun hardware) — e.g., LoRA rank > 256 + embed/lm_head + grad_ckpt
off. These candidates are research-only; their winning patches must be re-cast
into a submittable form (re-enable grad-ckpt, drop embed/lm_head, smaller rank)
before going to Kaggle. The bench runner will warn on `SUBMITTABLE = False`
candidates and refuse to T2/T3 promote them automatically.

For complex transformations, replace `PATCHES` with a function:

```python
def apply_patches(src: str) -> str:
    # arbitrary string transformation on arc_solver.py source
    return modified_src
```

## Running a candidate

```bash
# Smoke (T0 — 4 tasks, ~10 min on 4090)
python3 -m arc2.bench.run_candidate c00_baseline --tier T0

# Daily triage (T1 — 30 tasks, ~2 h on 4090)
python3 -m arc2.bench.run_candidate c01_more_augs --tier T1 --gpu 0

# Full eval (T2 — 120 tasks, overnight)
python3 -m arc2.bench.run_candidate c01_more_augs --tier T2 --gpu 0 --wall 28800

# Score-only (re-score existing outputs without re-running TTT)
python3 -m arc2.bench.run_candidate c01_more_augs --tier T1 --score-only
```

Outputs land in:
- `arc2/data/_bench_<name>/` — bz2-pickled per-augmentation candidates
- `arc2/bench/results/<name>/<tier>.json` — score + paired delta vs champion
- `arc2/bench/workdirs/<name>/` — the patched arc_solver.py and starter

## Decision rules

- T0 fail (crash, 0/4) → reject candidate, log in IMPROVEMENT_LOG
- T1 paired Δ ≥ +1pp → promote to T2
- T1 paired Δ ≤ -2pp → abandon
- T1 paired Δ in (-2, +1) → either run a sibling probing the same dim, or
  shelve
- T2 paired Δ ≥ +1pp CI-clear → promote to T3
- T3 mean accuracy ≥ champion → user-approved Kaggle submit

## Currently shipped candidates

| File | What | Tier | EV |
|---|---|---|---|
| `c00_baseline.py` | identity (reproduces 32.48 % champion) | T1 | 0 (sanity) |
| `c01_more_augs.py` | augment(n=2 → n=3), 16 → 24 augs | T1 | +1pp |
| `c02_voting_mix.py` | attempt_1=kgmon, attempt_2=probmul_3 | T1 | +0.7pp |
| `c03_longer_ttt.py` | num_train_epochs 1 → 2 (256 TTT steps) | T1 | +1.5pp |
| `c04_bigger_lora.py` | rank 256 → 384 + embed/lm_head (H100-only) | T1 | +1.5pp |
| `c05_higher_lr.py` | learning_rate 5e-5 → 1e-4 | T1 | +1pp |

If 3 of 5 pass T1 → next day's batch focuses on combining them.

## Extending — ensembling candidates (Phase 1 priorities)

Future candidates explicitly probing ensembling techniques:

| Idea | Sketch |
|---|---|
| 4B + 2B vote | run starter twice with different model_paths, dump to same _bench_ dir, decoder votes both |
| Multi-seed TTT | random_state=42, 43, 44 → 3 LoRA adapters per task, separate decode passes, vote |
| Multi-temperature decode | turbo_dfs at T={0, 0.5, 1.0} → 48 candidates total |
| Self-verification | for each candidate output, prepend (test_input, candidate) as 4th demo, score reverse |
| Bidirectional cycle | output→input adapter on top of input→output, filter by round-trip consistency |

Each gets its own candidate file once the simpler 5 above bank their wins
or losses.
