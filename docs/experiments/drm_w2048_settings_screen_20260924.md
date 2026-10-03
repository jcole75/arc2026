# W2048 DRM local settings screen (2026-09-24)

Status: **screen closed; saved-adapter AIRV-32 evaluations complete, with no
improvement**. This is an exploratory 12-task / 19-test-output ARC-2
development screen on the local RTX 3090. Do not treat its result as a Kaggle
submission score or as evidence of generalization to the other 18 tasks.

### Final screen results (2026-09-24)

| Arm | AIRV-8 exact top-2 | AIRV-32 exact top-2 | AIRV-32 fully solved tasks | TTT + AIRV-8 runtime | Extra AIRV-32 runtime | Validation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `g3_s1750_b12_cosine` | 4/19 | 4/19 | 2/12 | 2.91 h | 12.28 min | Four cohorts, 1,750 steps each, batch 12, clean submissions |
| `g6_s3500_b12_cosine` | 4/19 | 4/19 | 2/12 | 2.86 h | 10.20 min | Two cohorts, 3,500 steps each, batch 12, clean submissions |
| `g3_s1750_b32_cosine` | intentionally stopped | — | — | — | — | Physical batch 8 × accumulation 4; valid step-500 recovery saved, no scored result |
| `g3_s1750_b12_constant` | skipped | — | — | — | — | Not started after the historical audit |

The two completed arms solved the same four test outputs at both AIRV budgets, from tasks
`221dfab4` (2), `36a08778` (1), and `7666fa5d` (1). Independent scoring of
each saved AIRV-8 and AIRV-32 submission against the real solutions agrees
with the reported 4/19 exact-output result. The separate legacy task-weighted diagnostic is
2.5/12 for both; it is not the ARC-2 exact-output score. The earlier g15/3500
run on the same 1.6M checkpoint scored 5/19 on these tasks, but it used a
different LR and per-task update budget, so it is a descriptive reference.

The source is the 1.6M anchored edit-elastic W2048 checkpoint, SHA-256
`760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81`.
The challenge and solution panel hashes are respectively
`ee3e43d24fa3097dc6069cf5e87ad5d0a721047c40ca06cc29aeca9345118787`
and `d39ac6ff9c30e73e4ee082e1d23cd3a427f4d53e0ba3a7451da0cee681887160`.
The challenge contains support inputs/outputs and test inputs only. Solutions
are supplied separately for host-side exact-output scoring; the solver dataset
reports `query_labels_available=false`.

| Arm | Tasks per independent TTT cohort | Updates per cohort | Physical batch | Accumulation | Effective batch | Schedule | Relative support-view draws per task |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `g3_s1750_b12_cosine` | 3 | 1,750 | 12 | 1 | 12 | cosine, 1/7 warmup | 7,000 |
| `g6_s3500_b12_cosine` | 6 | 3,500 | 12 | 1 | 12 | cosine, 1/7 warmup | 7,000 |
| `g3_s1750_b32_cosine` | 3 | 1,750 | 8 | 4 | 32 | cosine, 1/7 warmup | 18,667 |
| `g3_s1750_b12_constant` | 3 | 1,750 | 12 | 1 | 12 | constant, no warmup | 7,000 |

All arms use Adam-Atan2 at peak LR `6e-5`, EMA `0.999`, fresh training
D4/color/translation augmentations, no stored augmentation pool, AIRV-8,
seed `20260817`, and deterministic Flash SDPA. The runner's explicit max-step
cap plus overprovisioned materialized epochs must produce the exact optimizer
step count in every cohort. OOM backoff is disabled so an arm cannot silently
change its physical/effective batch. Every completed arm must have a clean
submission audit and independently scored exact outputs.

The batch-32 arm intentionally holds optimizer steps constant, so it also
exposes 2.67 times as many augmented examples as batch 12. It measures that
combined practical setting, not a pure batch-size causal effect. The group-3
versus group-6 arms hold the approximate per-task example budget constant.

Historical context from earlier *different* settings: the same 1.6M
checkpoint scored 8/50 exact outputs on the full 30 tasks with two 15-task
cohorts, batch 12, 3,500 steps/cohort, and LR `3e-5`. It scored 5/19 on this
12-task subset. Another W2048 1.7M checkpoint scored 7/50 at group 3,
1,750 steps, batch 12 with constant LR `6e-5`; that checkpoint is not local.
These are descriptive references, not matched controls.

### Retrospective prior-results audit (2026-09-24)

This audit should have preceded the new queue. The strongest saved standalone
W2048 exact-output result is the **ordinary 1.8M checkpoint, one 30-task
cohort, physical batch 32, 3,500 optimizer steps, AIRV-32: 9/50**. Its
AIRV-8 decode was 8/50. The saved predictions were rescored against the same
real holdout30 solutions and projected onto this screen's first 12 tasks.

| Historical W2048 result | First 12 exact outputs | Full 30 exact outputs | Important difference |
| --- | ---: | ---: | --- |
| 1.8M, g30, native batch 32, 3,500 steps, AIRV-8 | 4/19 | 8/50 | Same AIRV as new screen, newer checkpoint |
| 1.8M, g30, native batch 32, 3,500 steps, AIRV-32 | **5/19** | **9/50** | Strongest saved standalone result |
| 1.8M, g30, logical batch 32 (micro 8 × accumulation 4), AIRV-32 repeat | 4/19 | 8/50 | Corrected logical-batch implementation; run variability |
| 2.0M, g30, logical batch 32, AIRV-32 | 4/19 | 7/50 | Later checkpoint did not improve top two |
| 1.6M, g15, batch 12, 3,500 steps/cohort, AIRV-8 | **5/19** | 8/50 | Same source as new screen but different LR and task exposure |

The older group-size screen at 1.6M divided only 3,500 total optimizer
updates over all cohorts. It gave group 1 only 117 steps/cohort, group 2
234, group 4 438, and group 8 875; its weak small-group scores do not
isolate group size at matched per-task exposure. A later 1.7M full-mask model
reached 7/50 with g3/1,750/batch12/AIRV-8, versus 5/50 with g30/3,500 on
that model, but checkpoint and schedule details limit transfer to the current
1.6M screen.

The current batch-32 arm does use the corrected logical dataloader: the
underlying ARC batch is constructed at 32 before slicing into four GPU
microbatches of 8. It is a new group-3/batch-32 interaction screen, not a
repeat of the old g30/batch-32 result. It ran about 2.7 times slower per
optimizer step than batch 12 on the 3090. At that measured rate, 120 tasks
in g3 cohorts would take about 78 GPU-hours, or about 20 hours on four
equally fast GPUs before AIRV, exceeding Kaggle's 12-hour limit. The arm was
intentionally stopped after the saved step-500 recovery state; no score is
claimed. The queued constant-LR arm was skipped. The parent run root and arm
contain `INTENTIONALLY_STOPPED_AFTER_HISTORICAL_AUDIT.json`; neither has a
`COMPLETE` marker. AIRV-32 rescoring of the two completed batch-12 adapters
also found no gain. No recommendation should be promoted from this 1.6M
screen.

The saved-adapter AIRV-32 follow-up uses
`drm/DenoisingRecursionModels/scripts/rescore_w2048_saved_ttt_airv32.py`
and writes under `airv32_rescore/` in the same local run root. It rebuilds
challenge-only AIRV-32 views for each completed cohort and evaluates the
retained final EMA checkpoint. It does **zero** additional TTT updates. This
checks whether the 4/19 AIRV-8 tie changes at the historically stronger view
budget; it does not match the 1.8M checkpoint or prove a group-size effect.
The group-3 AIRV-32 evaluation took 12.28 minutes for 627 views
(0.85 views/s); group 6 took 10.20 minutes for 627 views (1.03 views/s).
Both remained **4/19**. The six cohort manifests report
`query_labels_available=false`, all six submission repairs are clean, all
cohort and arm `COMPLETE` markers are present, and the GPU process exited.
Independent comparison with the real solutions found exactly the same four
hits at AIRV-8 and AIRV-32 for both settings. The historical 1.8M AIRV-32
run hit one additional output, `78332cb0` test 0, on this panel. Mean
per-query attempt-1 pixel accuracy, counting a wrong output shape as zero,
was 0.671 for group 3 and 0.781 for group 6 at AIRV-32, versus 0.740 for
the historical 1.8M run. Pixel accuracy is a secondary diagnostic; it does
not change the exact-output ranking.

Launcher:
`drm/DenoisingRecursionModels/scripts/run_local_w2048_settings_screen_20260924.sh`.
Artifacts and each arm's `protocol.json`, `run.log`, `run_report.json`,
`score_report.json`, `STEP_BUDGET_VALIDATED`, and `COMPLETE` live under
`/home/jcole75/arc2026-local-runs/drm_w2048_settings_screen_20260924`.
The parent `COMPLETE` is written only after all four arms succeed.

Before allocating GPU time to another W2048 settings screen, inventory saved
predictions and protocol records for the same checkpoint, task panel, batch,
group size, optimizer-step count, and AIRV budget. Rescore relevant saved
predictions against the real solutions, then write down the exact comparison
the new run can resolve and its projected Kaggle runtime. The retrospective
audit above is the baseline for that preflight.

The new settings did not clear the first-12 gain gate, so the staged remaining
18 tasks were not run. Those tasks are disjoint from this screen, although
they have appeared in prior historical holdout30 experiments and are not
untouched. The **1.8M g30/native-batch32/3,500-step/AIRV-32** recipe remains
the strongest saved standalone W2048 exact-output result (9/50 full30).

One matched next test, if more local GPU time is allocated, is the **same
1.8M checkpoint at g15/native-batch32/1,750 steps per cohort/AIRV-32 on the
full holdout30**. Set cosine warmup to 250 steps, half the historical
500-step warmup. Compared with the historical g30/3,500 run, this uses two
cohorts and the same 3,500 total optimizer steps and approximately the same
batch examples per task. It tests cohort size at matched source, physical
batch, support exposure, AIRV budget, and total compute. The observed local
effective-batch32 training rate projects to roughly four 3090 GPU-hours for
the 30-task TTT portion; measure the native-batch32 rate before extrapolating
to Kaggle L4s. Score full30 exact outputs and taskwise changes against the
saved historical baseline before promoting any new Kaggle configuration.
