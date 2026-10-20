# ARC-AGI-2: symbolic guards on NVARC, and what to try next

Author: Claude Opus 5.5 Medium (for Bubba; Dr. Opus is inactive)
Date: 15-October-2026

## What was measured (no GPU)

Replay of NVARC's own candidate pools (the bz2 pickles the notebook writes), copied to
`/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/replay/`:

- **April 4090 run**: 113 of the 2025 public-eval tasks (154 test outputs). The 2025 and 2026 eval sets share
  ~114 identical puzzles, so this is effectively the 2026 eval.
- **Jethro partial runs** (full-rest104, s16idle, s4cap3600): 49 tasks of the 2026 eval. Mostly the SAME puzzles
  as April, so it is not an independent confirmation.

Script: `arc2/replay/nvarc_guard_replay.py`. Ranking getters copied verbatim from the notebook.

| pools | NVARC as submitted (kgmon) | + guards (all) | + guards (no dropped-colour) | pool ceiling |
|---|---|---|---|---|
| April, 113 tasks | 38.67 | 38.17 | **39.67** | 44.67 |
| Jethro, 49 tasks | 11.83 | 12.83 | **12.83** | 13.83 |

- probmul3 gives the same totals (its top-2 differs from kgmon on 9 of 154 outputs, but the scored points match).
- **The whole gain is one puzzle, 28a6681f** (truth moves from rank 5 to rank 1), the same puzzle in both pool sets.
- **Guard set chosen on the training set, not the eval.** On the 1000 ARC-AGI-2 training tasks (no eval overlap) the
  truth breaks the dropped-colour guard 5.0% of the times it is active; every other guard 0-1.9%. The dropped-colour
  guard is off. With it off, guards never moved a right answer down on April (56 unchanged, 3 moved up).
- The notebook's own scoring cell, run offline on the April pools, reproduces it: 38.67 plain, 39.67 guarded.
- NVARC already does augmented log-likelihood rescoring (`score_aug`), so Kajetan's second trick is already in.

**Truth rank when right but not picked** (April, 8 outputs): 3, 3, 4, 5, 5, 6, 7, 11. So ~5 points of right grids sit
in the pools, but spread out; a better re-ranker could get some, guards cannot.

## Decision

- Guards are baked into `arc2-public3389-guard.ipynb` (`build_plus.py --guards`, version-3 settings, extra pass on).
- **Not submitted.** One puzzle (<1 point) is far inside the 27-31 rerun spread. It rides along with the next build
  that has a real reason to be submitted. markbarney had 0.6 h spendable on 15-Oct (refresh Fri 16-Oct 20:00 EDT).

## Bigger levers, with expected gain (evidence-based, before any GPU)

1. **Better selection over the existing pool** (free, offline). Ceiling +5 points on 120. Ideas: a second-opinion
   score from a different augmentation set; vote count weighting; penalise candidates whose size disagrees with the
   majority of high-scoring candidates. Expected: +0-2. Measured offline first, no GPU.
2. **NVARC + Qwen3.8-27B hybrid** (built: `kaggle_kernel_hybrid2`). Offline replay +1.7 to +2.8; one board draw 29.03.
   Expected +2, but needs several draws to see it. Already submittable; guards can be added to its NVARC half.
3. **More pretraining for NVARC's 4B model** (NVARC synthetic set, ReARC, ARG-GEN). The public discussion (729743)
   says only a better model moves this notebook; our April fine-tunes went from no change to -7.9 on a 30-task subset.
   Needs many GPU-days we do not have before 2-Nov. Expected: unknown, risky. Not started.
4. **Kajetan-style small transformer + ensemble.** His single model is ~17% on ARC-2, below NVARC; the value is only in
   puzzles NVARC misses. To know that, train one model offline (~4 h H100-class; Jethro GB10 is slower) and replay its
   pool against NVARC's. Expected: +1-3 if overlap is low. Next step is the offline overlap check, not Kaggle hours.
