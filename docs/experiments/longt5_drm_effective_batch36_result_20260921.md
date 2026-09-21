# LongT5-DRM effective-batch-36 result

**Completed:** 2026-09-21 12:34:10 CDT  
**Status:** complete; all ten cohorts validated; no `FAILED` marker  
**Evaluation:** frozen ARC-AGI-2 holdout30, 30 tasks and 50 test outputs

## Result

ARC-AGI-2 is reported by exact test outputs. The effective-batch-36 run reached
**9/50 top-two exact outputs (18.0%)**, compared with **7/50 (14.0%)** for the
matched physical-batch-12 run. Attempt-one exact outputs increased from 6/50
to 8/50. This is a gain of two exact outputs, or four percentage points, on
this panel.

| Run | Physical batch | Accumulation | Optimizer batch | Updates / cohort | Effective examples | Top one | Top two | Fully solved tasks | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched baseline | 12 | 1 | 12 | 1,750 | 210,000 | 6/50 | 7/50 (14.0%) | 3/30 | 6h26m52s |
| Effective batch 36 | 12 | 3 | 36 | 1,750 | 630,000 | 8/50 | **9/50 (18.0%)** | 4/30 | 27h58m28s |

The older task-weighted diagnostic moved from `13/3 = 4.333/30` to
`14/3 = 4.667/30`. That diagnostic is retained for continuity with earlier
local reports; it is not the ARC-AGI-2 competition score.

## Protocol

Both runs used the LongT5-conditioned W1280 checkpoint at step 1,900,000,
group size 3, ten cohorts, 1,750 optimizer updates per cohort, Adam-Atan2,
constant LR `6e-5`, weight decay `0.1`, EMA `0.999`, AIRV-8, seed `20260817`,
and deterministic Flash SDPA. Training used pool-0 identity support rows with
fresh online D4, color, and translation transformations. The treatment changed
only gradient accumulation from one to three, so each update consumed 36
freshly transformed examples instead of 12. Eight preflight logical batches
had distinct augmented-input hashes.

The DRM backbone used no conventional attention or MLP dropout. The frozen
LongT5 encoder remained in evaluation mode, so its configured dropout was
inactive. Existing stochasticity came from the online transformations,
diffusion noise, and halt exploration.

Every treatment cohort reported physical microbatch 12, accumulation 3,
optimizer batch 36, and exactly 1,750 completed optimizer updates. The final
markers were `COMPLETE` and `STEP_BUDGET_VALIDATED`, with no `FAILED` marker.

## Exact-output changes

The treatment gained one additional exact output on each of `36a08778`,
`221dfab4`, and `b6f77b65`, while losing the exact output on `53fb4810`.
The net change was therefore +2 outputs. Treatment top-two hits were:

- `36a08778`: 2/2
- `7666fa5d`: 1/1
- `221dfab4`: 2/2
- `4a21e3da`: 2/2
- `b6f77b65`: 2/3

## Interpretation

The result supports the hypothesis that greater per-update augmentation
diversity can improve LongT5-DRM TTT at fixed optimizer-update count. It is one
30-task panel, so the two-output gain remains noisy. The treatment is also not
Kaggle practical: it used three times as many training examples and took about
4.35 times as long on the local RTX 3090. A Kaggle candidate should seek the
same regularization or diversity benefit without optimizer batch 36.

## Artifacts

Treatment root:

```text
/home/jcole75/arc2026-local-runs/drm_longt5_step1900k_g3s1750_b12ga3_eff36_freshaug_holdout30_20260920
```

Baseline root:

```text
/home/jcole75/arc2026-local-runs/drm_longt5_step1900k_g3s1750_holdout30_20260919
```

Treatment artifact hashes:

```text
submission.json          e1523dc5f6bb5aeb0886bf8287fad87b373ca6446186db2d9ea398619a362ab5
official_score.json      7ece916800a1e35c82ec5e18d68699ed31e4b5f2f76566e30fb6df4a8264f56d
STEP_BUDGET_VALIDATED    e3c281b4bc0924ab775f67c86a53f6ec82aee69319481f77774ef9493c2bd539
```
