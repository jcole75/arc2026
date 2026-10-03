# W1280 noise horizons and intermediate candidates — 2026-09-22

Completed local ARC-2 evaluation on the fixed 30-task, 50-test-output panel.
Report exact test outputs, counting either of two attempts as a hit; do not use
legacy task-weighted `official_score.json` values as the ARC-2 competition metric.
These are local results, not Kaggle hidden scores.

| Treatment | Steps | Top-1 | Top-2 |
|---|---:|---:|---:|
| Baseline without noise | 1750 | 8/50 | 10/50 |
| Recurrent weight noise .001 | 1750 | 7/50 | 8/50 |
| Recurrent weight noise .001 | 2000 | 9/50 | 10/50 |
| Recurrent weight noise .001 | 2250 | 7/50 | 7/50 |

All three noise runs completed all ten cohorts and passed their saved
STEP_BUDGET_VALIDATED checks. Common recipe: W1280 step 1600000, group 3,
batch 12, accumulation 1, AIRV8, augmentation pool 0 with online D4/color/
translation, Adam-Atan2 LR 6e-5 with cosine decay, EMA .999, deterministic
CUDA/Flash SDPA, seed 20260817. Noise warms up over 100 steps and anneals
from step 1500 to zero at 2000. Increasing the horizon also stretches the
cosine schedule and fractional LR warmup. No top-2 improvement over baseline.

## Intermediate clean-grid harvesting

Replayed original baseline adapted checkpoints and saved AIRV8 data, without
repeating TTT. Included pre-final predicted clean grids with per-trajectory
deduplication. First launch failed before inference because Hydra required
`+evaluators.0.include_intermediate_candidates=true`; corrected replay completed.

Final-plus-intermediate voting scored 8/50 top-1 and 10/50 top-2, with exactly
the same ten top-2 hits as the baseline. Correct grids occurred somewhere in
the candidate pool for 12 outputs; every one already had a final-state vote.
No new exact candidate was contributed exclusively by intermediate states.
The four tested label-blind fusion rankings scored 6–8/50 top-2. Oracle
selection between source rankings is diagnostic, not a deployable score.
Retain the cheaper original baseline pending stronger evidence.

## Artifact locations

Baseline: `/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500`.

Noise arms: `/home/jcole75/arc2026-local-runs/drm_w1280_step1600k_g3s{1750,2000,2250}_b12_weightnoise001_holdout30_20260921`.
Each contains `submission.json`, `score_report.json`, and protocol validation.

Intermediate replay: `/home/jcole75/arc2026-local-runs/drm_w1280_step1600k_g3s1750_intermediate_replay_20260921`.
Contains `score_intermediate_votes.json`, `candidate_diagnostics.json`, and
`final_intermediate_fusion_summary.json`.

## Authorized follow-up runs

1. Repeat 2000 steps, batch 12, noise .001, training seed 20260922 and evaluation
   seed 20260817. A new seed tests sensitivity to stochastic training; one repeat
   cannot rule out stochasticity. Deterministic CUDA remains enabled.
2. Then 2000 optimizer steps, microbatch 8 × accumulation 4 = effective batch 32,
   same noise schedule, original training/evaluation seed 20260817 to compare
   against the completed 2000-step batch-12 arm. Materialized epoch budget is
   increased to 12000 to supply enough microbatches; optimizer cap stays 2000.
   Same LR, group size, panel, AIRV8, augmentation policy, and EMA.

Follow-up run directories under `/home/jcole75/arc2026-local-runs/`:
- `drm_w1280_step1600k_g3s2000_b12_weightnoise001_seed20260922_holdout30_20260922`
- `drm_w1280_step1600k_g3s2000_eb32_m8a4_weightnoise001_seed20260817_holdout30_20260922`

Both launchers validate completed optimizer steps and effective batch from each
cohort's finetune report. Follow-up task-weighted diagnostic filenames explicitly
say `task_weighted_diagnostic.json` to avoid the legacy official-score ambiguity.

## Similarity-clustered TTT cohorts (queued 2026-09-30)

User idea: train each group-3 TTT cohort on *related* tasks instead of arbitrary triples. With
cohort balancing off, the runner partitions consecutive triples of the challenge-file order, so
the arm only reorders `suite/challenges.json`. The model code is unchanged.

- **Clustering:** `scripts/cluster_drm_cohorts.py`.
  - Embedding: RAT CodeT5 mean-pooled embedding of the legacy prompt, cosine similarity.
  - Partition: greedy triples, then swap local search.
  - Mean within-cohort cosine: 0.751 clustered, 0.666 for the original triples, 0.664 for all pairs.
  - Cohorts are listed in `cohorts.json` in the run directory.
- **Recipe:** the no-noise W1280 step-1.6M g3 s1750 b12 AIRV8 recipe (the best local recipe, 10/50 top-2 from the Aug-22 projected run).
  - Launchers are derived from the s1750 noise launcher with the noise overrides removed.
  - Seed 20260817; deterministic CUDA.
- **Runs** (3090, sequential via `arc2026-local-runs/drm_cluster_queue_20260930.sh`, about 6 h each):
  1. `drm_w1280_step1600k_g3s1750_b12_nonoise_clustered_holdout30_20260930`
  2. `drm_w1280_step1600k_g3s1750_b12_nonoise_control_holdout30_20260930`: the original cohort order with current runner code, as a same-code control.
- **Caveat:** 30 tasks give weak clusters. The Kaggle rerun (about 240 tasks) would allow tighter triples.
3. `drm_w1280_step1600k_g3s1750_b12_nonoise_eval120clustered_holdout30_20260930` (queued after the control via `drm_eval120_waiter_20260930.sh`).
   - **Design:** partition all 120 ARC-2 eval tasks into 40 similarity triples, then run only the 23 cohorts containing a holdout30 task (69 tasks, about 2.3x compute, about 14 h). The other tasks are unscored companions.
   - **Scoring:** the holdout30 subset only; the run's own score_report covers all 69 tasks.
   - **Why it matters:** this simulates Kaggle, where about 240 tasks allow cohorts from a bigger pool at no extra cost.
   - **Similarity:**
     - a holdout task's 2 nearest neighbours average 0.816 cosine from eval120, against 0.779 from holdout30 only;
     - forced-partition within-cohort mean is 0.774 for the 23 holdout cohorts, against 0.750 for holdout30-only clusters and 0.666 for the original triples.
   - **Note:** DRM_AIRV_TASK_IDS was left unset, so AIRV runs on all 69 tasks (cheap; avoids missing-prediction fallbacks).

### Results (2026-10-01 06:00, holdout30 exact outputs, top-2)

| arm | top-1 | top-2 |
|---|---|---|
| Aug-22 projected baseline (older runner code) | 8 | 10 |
| control: original triples, current code | 6 | 7 |
| clustered within holdout30 | 7 | 8 |
| eval120-clustered (final, 23/23 cohorts) | 7 | 9 |

- **Where the arms differ:** every difference between arms comes from three tasks (221dfab4, 4a21e3da, b6f77b65), each flipping by one output.
- **Final (2026-10-01 ~08:00):** eval120 finished at 7/9; the last 4 holdout tasks were unsolved by every arm, as expected.
- **Trend:** control < clustered < eval120 is monotone in cohort similarity, but each step is +1 output, which is within the run-to-run noise. The same triples on current code lose 3 outputs against the Aug-22 run.
- **Not yet established:** a seed replicate of control vs eval120 is needed before any claim.

**Final (2026-10-01 07:24):** eval120-clustered completed all 23 cohorts and validated its step budget. Holdout30 top-2 scores:

| arm | outputs top-2 / 50 | task-macro top-2 / 30 |
|---|---|---|
| control | 7 | 4.17 |
| clustered within holdout30 | 8 | 4.67 |
| eval120-clustered | 9 | 5.00 |

The 4 pending tasks added nothing. The trend is monotone in cohort similarity, but it rests on single runs and on 1-output steps.
