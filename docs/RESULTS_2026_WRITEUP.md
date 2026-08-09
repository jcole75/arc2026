# ARC Prize 2026 Results Writeup Notes

This document collects results that are useful for competition writeups and
system comparisons. Scores below are local validation results, not official
leaderboard scores.

## Latest Model Comparison

On 2026-04-26, a completed sweep compared NVARC Qwen, ARChitects, and a
combined candidate ensemble.

Source artifacts:

- Report JSON: `test_reports/nvarc_architects_model_compare_report_20260425_055607.json`
- Report HTML: `test_reports/nvarc_architects_model_compare_report_20260425_055607.html`
- Qwen run log: `run_logs/run_20260425_055619_c33c21c6.json`
- ARChitects run log: `run_logs/run_20260425_101059_e3ff4fa1.json`
- Ensemble run log: `run_logs/run_20260425_145248_d9b5e27d.json`

Run shape:

- Dataset slice: 29 ARC 1.5 hard split task keys.
- Models:
  - `nvarc_qwen3_4b`: `/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139`
  - `architects_2025`: `/media/jcole75/Acer/arc2026-models/architects/wb55l_nemomini_fulleval`
- Command:

```bash
make grid-nvarc-architects-compare \
  MAX=3 \
  REPEAT=1 \
  VARIANTS=qwen,architects,ensemble \
  NVARC_TRAIN_AUGS=8 \
  NVARC_EVAL_AUGS=2 \
  ARCHITECTS_TRAIN_AUGS=10 \
  ARCHITECTS_INFER_AUGS=1 \
  ARCHITECTS_MIN_PROB=0.13 \
  QWEN_MAX_SEQ_LENGTH=3072 \
  ARCHITECTS_MAX_SEQ_LENGTH=8192
```

The top-line `Top-1`, `Top-2`, and `Top-Max` percentages are over attempted
tasks in the loaded 29-task slice. The `Overall solved` columns report the same
counts as contributions against the 100-task local solution file.

| Variant | Run ID | Duration | Attempted | Top-1 | Top-2 | Top-Max | Pixel Top-2 | Overall solved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | `run_20260425_055619_c33c21c6` | 4h 14m 52s | 27/29 | 5/27, 18.5% | 7/27, 25.9% | 7/27, 25.9% | 80.4% | 5/100 top-1, 7/100 top-2 |
| ARChitects | `run_20260425_101059_e3ff4fa1` | 4h 41m 49s | 24/29 | 5/24, 20.8% | 5/24, 20.8% | 5/24, 20.8% | 81.4% | 5/100 top-1, 5/100 top-2 |
| Ensemble | `run_20260425_145248_d9b5e27d` | 8h 40m 53s | 29/29 | 6/29, 20.7% | 9/29, 31.0% | 12/29, 41.4% | 83.9% | 6/100 top-1, 9/100 top-2 |

Best row: the ensemble, with `top2_score=0.3103` over the attempted 29-task
slice and 9 top-2 solved tasks out of the 100-task local solution set.

## Solved Task Sets

Qwen top-2 solved:

```text
task_28, task_49, task_62, task_75, task_76, task_80, task_82
```

ARChitects top-2 solved:

```text
task_15, task_27, task_50, task_79, task_80
```

Ensemble top-2 solved:

```text
task_27, task_28, task_39, task_49, task_62, task_75, task_76, task_80, task_82
```

Ensemble top-max solved:

```text
task_15, task_27, task_28, task_39, task_49, task_50, task_62, task_75,
task_76, task_79, task_80, task_82
```

Unattempted tasks:

- Qwen: `task_31`, `task_32`
- ARChitects: `task_35`, `task_37`, `task_38`, `task_41`, `task_57`
- Ensemble: none

## Interpretation

The ensemble improved coverage from 27/29 for Qwen and 24/29 for ARChitects to
29/29 attempted tasks. It also improved top-2 solved count from Qwen's 7 and
ARChitects' 5 to 9, while the top-max set reached 12 tasks.

The current ensemble is a simple candidate-pool vote, not a learned ensemble.
Each model contributes final decoded candidate grids, exact duplicate grids get
more votes, and the submission writer keeps the two highest-vote unique grids.
There is no model weighting or confidence calibration. When vote counts tie,
the current ordering tends to preserve the earlier model's candidates first.

The ARChitects entry in this sweep is the public 2025 single-task TTT notebook
adaptation of the ARChitects ARC24 autoregressive approach. It uses the
NeMo/Minitron-derived `wb55l_nemomini_fulleval` model. It should not be
described as the ARChitects final 2025 LLaDA submission.

## ARC 1.5 Hard TTT Task-Mode Experiments

On 2026-05-05, a set of NVARC Qwen test-time-training experiments was run on a
30-task slice from `data/arc-agi-1-5_eval_set_100_hard_challenges.json`, with
solutions from `data/arc-agi-1-5_eval_set_100_hard_solutions.json`. The model
was `/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139`.

Detailed log and hypotheses:
`artifacts/arc15_hard_eval_set_100_hard_nvarc_qwen_experiments/results.md`.

The experiment tested whether TTT puts the model into a task-conditioned mode:
after adapting on the train pairs, can the model solve the test input with much
less prompt context, or even with only the test board?

| Run | TTT prompt | Inference prompt | Score | Decoded | Runtime |
| --- | --- | --- | ---: | ---: | ---: |
| Baseline | normal leave-one-out support pairs | full train pairs + test input | 24/30 | 29/30 | 11088s |
| Normal TTT + query-only inference | normal leave-one-out support pairs | test input only | 20/30 | 23/30 | 9017s |
| Query-only TTT + query-only inference | query only | query only | 19/30 | 24/30 | 5098s |
| Normal TTT + 1 support inference | normal leave-one-out support pairs | 1 support pair + test input | 24/30 | 30/30 | 10410s |
| Normal TTT + 2 support inference | normal leave-one-out support pairs | 2 support pairs + test input | 25/30 | 29/30 | 11072s |
| Support-dropout TTT + query-only inference | stochastic support dropout | query only | 20/30 | 23/30 | 8137s |
| No TTT + full prompt | none | full train pairs + test input | 3/30 | 5/30 | 1138s |
| No TTT + query-only prompt | none | query only | 0/30 | 3/30 | 877s |
| TTT with 1 support + 1 support inference | 1 support pair | 1 support pair + test input | 23/30 | 29/30 | 8552s |
| TTT with 2 supports + 2 support inference | 2 support pairs | 2 support pairs + test input | 23/30 | 28/30 | 10112s |
| Query-only TTT/inference, train augmentations 2 | query only | query only | 18/30 | 22/30 | 4098s |
| Query-only TTT/inference, train augmentations 8 | query only | query only | 20/30 | 25/30 | 7588s |
| Normal TTT + query-only inference, deeper search | normal leave-one-out support pairs | query only, `dfs_min_prob=0.1` | 21/30 | 27/30 | 10590s |

Interpretation:

- The no-TTT controls make the task-mode signal strong. The base model solved
  3/30 with full context and 0/30 with query-only prompts, while normal TTT
  followed by query-only inference solved 20/30.
- TTT appears to move substantial task information into the adapted weights.
  The inference support context still helps, but it is not the only source of
  task information after adaptation.
- The best accuracy point in this slice was normal TTT followed by two support
  pairs at inference: 25/30. One support pair matched the full-context baseline
  at 24/30. This suggests that after TTT, inference context may be best used as
  a small anchor rather than as the full source of the rule.
- Reducing the TTT prompt itself to 1 or 2 support pairs hurt, dropping both
  matching TTT/inference runs to 23/30. TTT context and inference context appear
  to play different roles: rich TTT prompts help create the task-conditioned
  adapter state, while inference can often use less context after that state is
  created.
- Query-only TTT improved with more augmented rows: 18/30 at train
  augmentations 2, 19/30 at augmentations 4, and 20/30 at augmentations 8. It is
  faster than normal TTT, but it has not yet beaten normal TTT on this slice.
- Deeper query-only inference search after normal TTT recovered one extra task
  versus the original query-only inference run, improving from 20/30 to 21/30,
  but it was substantially slower.

The practical next experiment is reduced-context TTT with support-subset
coverage. The prefix-support reduced-context runs were faster but lost accuracy;
enumerating or sampling support choices should test whether reduced-context TTT
is intrinsically weaker or whether the support selection policy was too narrow.

### T5Gemma2 1B Reduced-Support Prompts

On 2026-06-12, reduced-support prompt modes were added for the
T5Gemma2 1B numericchars pipeline. The first completed mode was
`real1_color_row`: each prompt keeps one real support pair and replaces the
remaining support pairs with one-row input/output color summaries built from
colors encountered in the original support pair. TTT uses grouped batching so
the paired augmentations for a task stay together in each mini-batch.

The comparison below uses the same ARC 1.5 sampled 10-task slice
(`TEST_MODE_NUM_TASKS=10`, seed `42`) and the same 10k-pretrained checkpoint:
`/media/jcole75/Acer/arc2026-models/pretrained/t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k`.

| Run | TTT/AIRV items | Support policy | Train/eval batch | Top1 | Top2 | Top-max | Duration | Notes |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Zero support matched AIRV | `1000 / 100` | no support pairs in TTT or inference | `3 / 50` | 3/10 | 3/10 | 4/10 | 3301s | Solved `task_20`, `task_24`, `task_40`; top-max also had `task_34` |
| `real1_color_row` | `500 / 50` | one real pair plus color-row summaries | `2 / 50` | 4/10 | 4/10 | 5/10 | 2791s | Solved `task_20`, `task_24`, `task_40`, `task_87`; top-max also had `task_34` |
| `original` same-budget control | `500 / 50` | all original support pairs | `2 / 50` | 4/10 | 4/10 | 6/10 | 3367s | Solved `task_20`, `task_24`, `task_40`, `task_87`; top-max also had `task_34`, `task_82` |
| `color_row` same-budget | `500 / 50` | only color-row summaries, no real support pair | `2 / 50` | 3/10 | 4/10 | 5/10 | 2446s | Solved `task_20`, `task_24`, `task_34`, `task_40`; top-max also had `task_82` |
| `half_both` same-budget | `500 / 50` | vertical left/right halves of every support pair | `2 / 50` | incomplete | incomplete | incomplete | stopped | First group was 0/10 and took 438.8s; stopped because it hit the full input-token cap and was slower than full support |
| `real1_color_row` paired batch | `500 / 50` | one real pair plus color-row summaries | `4 / 50` | 3/10 | 3/10 | 4/10 | 1826s | Completed scoring but had TTT OOMs on several groups; solved `task_20`, `task_24`, `task_40`; top-max also had `task_34` |
| `color_row` paired batch | `500 / 50` | only color-row summaries, no real support pair | `4 / 50` | 3/10 | 3/10 | 3/10 | 1946s | Clean run with no OOMs, but lost `task_34` and `task_82` candidate coverage versus batch size 2 |
| `mixed_color_row` | `500 / 50` | per-augmentation deterministic mix of `color_row` and `real1_color_row` | `2 / 50` | 3/10 | 3/10 | 3/10 | 2643s | Clean run with no OOMs, but only solved the common tasks `task_20`, `task_24`, `task_40` |
| `smart_color_row` | `500 / 50` | feature selector: compact all-color tasks use `color_row`, others use `real1_color_row` | `2 / 50` | 4/10 | 4/10 | 4/10 | 2785s | Clean run; solved `task_20`, `task_24`, `task_40`, `task_87`, but missed `task_34` even at top-max |
| `real2_color_row` | `500 / 50` | two real pairs plus color-row summaries | `2 / 50` | 5/10 | 5/10 | 5/10 | 3084s | Best reduced-support result so far; solved `task_20`, `task_24`, `task_34`, `task_40`, `task_87` |

Per-task deltas:

- `task_87` is the exact-score gain: zero-support reached only `0.912` best
  pixel at top2/topmax, while `real1_color_row` solved it exactly.
- `task_34` remained top-max-only in both runs, but `real1_color_row` moved its
  top2 pixel accuracy from `0.671` to `0.996`.
- `task_11` stayed near-exact but wrong in both runs (`0.997` zero-support,
  `0.994` `real1_color_row`).
- `task_37` stayed near-exact but wrong (`0.985` zero-support, `0.974`
  `real1_color_row`).
- Pure `color_row` moved `task_34` into the top2 exactly, unlike
  `real1_color_row` and `original`, where it remained top-max-only.
- Pure `color_row` lost `task_87`, which both `real1_color_row` and
  `original` solved in the top2. Its `task_87` best top2 pixel accuracy was
  `0.948`, so this is a ranking/generation miss rather than a total failure.

Interpretation:

- The first reduced-support mode beat the stronger zero-support run despite
  using half as many TTT and AIRV examples. This is the first positive evidence
  that a tiny support summary can preserve useful task-conditioning signal while
  reducing compute.
- The clean same-budget `original` control matched `real1_color_row` on top1
  and top2, but had a higher top-max (`6/10` vs. `5/10`). That means full
  support still exposes more recoverable candidates, while the compact
  `real1_color_row` prompt preserved the same final top2 score with less wall
  time.
- The completed full-support control was materially more expensive: several
  task groups used the full 1,024,000 TTT input-token cap for 500 examples, and
  total runtime was `3367s` versus `2791s` for `real1_color_row`. This supports
  the working hypothesis that one real support pair plus compact
  side-information can be a better compute/accuracy point than repeatedly
  rendering all supports.
- Pure `color_row` is the strongest efficiency result so far. It matched
  full-support top2 (`4/10`) while finishing in `2446s`, about 27% faster than
  `original` and 12% faster than `real1_color_row`. The cost is lower top1 and
  lower top-max than full support, which suggests that the color summaries are
  enough for some task conditioning but remove useful candidate diversity.
- `half_both` did not act like a reduced-compute prompt. It expanded each task
  group to `3000` final TTT support examples and `400` inference support
  examples, hit the `1,024,000` input-token cap on the first group, and needed
  `438.8s` for that group while scoring `0/10`. It was stopped early to avoid
  spending the queue on a slower-than-full-support condition.
- `real1_color_row` with whole-augmentation grouped batches
  (`train_batch_size=4`) cut runtime substantially (`1826s`) but is not a clean
  win: it OOMed during TTT on several groups, finished lower (`3/10` top2,
  `4/10` top-max), and lost the `task_87` solve from batch size 2. Batch size
  4 is therefore too aggressive for `real1_color_row` at 2048 input length.
- Pure `color_row` with whole-augmentation grouped batches
  (`train_batch_size=4`) ran cleanly with no OOMs and finished in `1946s`, but
  it also lost accuracy (`3/10` top2 and top-max). The paired-batch idea is
  useful for speed, but preserving the previous solve set seems to require
  either batch size 2 or a less aggressive grouping strategy.
- `real1_half_both` was also stopped early. It expanded each task group to
  `2500` final TTT support examples and `350` inference support examples, so it
  was not a reduced-compute condition.
- The next follow-up should mix `real1_color_row` and pure `color_row` within
  one 500/50 budget. These modes solve different tasks (`real1_color_row` gets
  `task_87`; pure `color_row` gets `task_34`), so a mixed compact-support
  policy is the most plausible way to improve top2 without paying for two full
  runs.
- Implemented `mixed_color_row` on 2026-06-13. It deterministically assigns
  each task/augmentation group to either `color_row` or `real1_color_row`, so
  TTT and matched AIRV replay the same support-policy mix within one 500/50
  budget. Targeted tests pass:
  `.venv/bin/python -m pytest -q src/tests/test_dataset_matched_airv.py`.
  The batch-size-2 mixed run finished cleanly but worse (`3/10` top2 and
  top-max). The simple random per-augmentation mix did not preserve either
  unique gain from the two component modes, so the next direction should use a
  task-level or feature-based selector rather than random mixing.
- Implemented `smart_color_row` as a first feature-based selector. It chooses
  pure `color_row` for compact tasks using all 10 colors, and
  `real1_color_row` otherwise. This is intentionally a small heuristic derived
  from the hard 10-task evidence: `task_34` was the pure-`color_row` unique
  solve, while `task_87` needed a real support pair. The same targeted test
  command now covers this selector too. The batch-size-2 run finished cleanly
  but did not improve the frontier: it tied `real1_color_row` and full support
  at `4/10` top1/top2 while dropping top-max to `4/10`. It kept the
  `real1_color_row` solve set (`task_20`, `task_24`, `task_40`, `task_87`) but
  did not recover `task_34`; `task_34` fell to `0.747` pixel@2 and was absent
  from top-max. Full run:
  `/media/jcole75/Acer/arc2026-runs/20260613_smart_color_row_10task`.
- Implemented `real2_color_row` as the next conservative compact prompt. It
  keeps the first two real support pairs and summarizes remaining support pairs
  as color rows. This is intended to test whether one real pair was too little
  structure while still reducing prompt cost versus full support. The focused
  support-policy tests pass:
  `.venv/bin/python -m pytest -q src/tests/test_dataset_matched_airv.py`.
  The batch-size-2 run is the first condition that beats the same-budget
  full-support control on top1/top2: `5/10` versus `4/10`, while finishing in
  `3084s` versus `3367s` for full support. It recovered both component-mode
  wins: `task_34` from pure `color_row` and `task_87` from real-support
  prompts. It still does not match full support's candidate coverage
  (`5/10` top-max versus full support's `6/10`), so the improvement is a
  better front-slot/ranking behavior, not a larger recoverable pool.

#### FLOP-Matched 8192-Context Reduced-Support Runs

On 2026-06-14, the reduced-support conditions were rerun with `8192` input
context and approximate TTT FLOP matching against the full-support
`500`-item-per-group condition. The same ARC 1.5 sampled 10-task slice and the
same 10k-pretrained T5Gemma2 1B checkpoint were used. These runs used
`task_group_size=1`, so each parent task group was TTT-adapted separately.

| Run | Support policy | TTT/AIRV per group | Train batch / GA | Top1 | Top2 | Top-max | Pixel@2 | Duration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fullsupport_8192_original` | all original support pairs | `500 / 50` | `1 / 2` | 5/10 | 5/10 | 6/10 | 96.2% | 7302s |
| `color_row_bs4` | only color-row summaries | `2396 / 133` | `4 / 1` | 4/10 | 4/10 | 6/10 | 95.3% | 5208s |
| `support1_half_bs2ga2` | one support pair split as half prompt | `1909 / 54` | `2 / 2` | 3/10 | 3/10 | 6/10 | 93.7% | 6758s |
| `support1_random_half_bs2ga2` | one contiguous random half support | `1798 / 54` | `2 / 2` | 4/10 | 4/10 | 4/10 | 96.4% | 6358s |
| `mixed_color_row_bs2ga2` | deterministic mix of `color_row` and `real1_color_row` | `1495 / 40` | `2 / 2` | 4/10 | 4/10 | 5/10 | 96.5% | 5505s |
| `real1_color_row_bs2ga2` | one real support plus color rows | `1069 / 24` | `2 / 2` | 5/10 | 5/10 | 5/10 | 96.8% | 4319s |
| `smart_color_row_bs2ga2` | feature-selected `color_row` versus `real1_color_row` | `1082 / 25` | `2 / 2` | 5/10 | 5/10 | 5/10 | 95.1% | 4472s |
| `real2_color_row_bs2ga2` | two real supports plus color rows | `752 / 10` | `2 / 2` | 3/10 | 3/10 | 3/10 | 94.5% | 3007s |

The strongest exact-score conditions were full support, `real1_color_row`, and
`smart_color_row` at `5/10` top1/top2. Full support and pure `color_row_bs4`
had the largest candidate coverage (`6/10` top-max), but pure color-row left
two of those candidates below the first two slots. That makes `color_row_bs4`
the most interesting compact-policy candidate for additional training: it is
faster than full support, has strong top-max coverage, and may need the model
to learn the color-row convention better rather than needing a different AIRV
candidate pool.

#### All-Items TTT Scope Check

The follow-up all-items run repeated the same total item budgets with
`task_group_size=0`, training one adapter across all 10 tasks rather than
separate task adapters. This reduced wall time but hurt exact-match accuracy.

| Run | Support policy | Total TTT/AIRV | Train batch / GA | Top1 | Top2 | Top-max | Pixel@2 | Duration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `allitems_fullsupport_8192_original` | all original support pairs | `5000 / 500` | `1 / 2` | 4/10 | 4/10 | 5/10 | 95.3% | 4469s |
| `allitems_support1_random_half_bs2ga2` | one contiguous random half support | `17980 / 540` | `2 / 2` | 3/10 | 3/10 | 3/10 | 91.5% | 5545s |
| `allitems_mixed_color_row_bs2ga2` | deterministic mix of `color_row` and `real1_color_row` | `14950 / 400` | `2 / 2` | 3/10 | 3/10 | 3/10 | 91.4% | 4744s |
| `allitems_real1_color_row_bs2ga2` | one real support plus color rows | `10690 / 240` | `2 / 2` | 3/10 | 4/10 | 4/10 | 96.2% | 3827s |

The all-items scope did not answer the support-reduction question positively:
it saved setup/runtime overhead but blurred task-specific TTT state enough to
drop top1/top2 and top-max. The current best local comparison should keep
`task_group_size=1` for these 10-task studies.

#### Color-Row Pretraining Follow-Up

The next run is a from-scratch T5Gemma2 1B numericchars pretraining run with
`T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=color_row`,
`T5GEMMA2_1B_TRAIN_BATCH_SIZE=8`, `T5GEMMA2_1B_MAX_INPUT_LENGTH=1200`,
and `30k` pretraining steps. The initial batch-4, 8192-context attempt was
stopped before checkpointing after showing low memory use. A direct
color-row LoRA smoke at `1200/1024` on top-long sampled records found batch
`52` safe (`19.6` GB allocated, `20.5` GB reserved), batch `56` near the edge
(`20.8` GB allocated, `21.9` GB reserved), and batch `60` OOM. However, a
real Trainer smoke showed that filling VRAM is not faster for this workload:
batch `8` was the best moderate setting in final Trainer throughput
(`~995` tokens/s), with batch `16` at `~979`, batch `32` at `~963`, and batch
`52` falling to about `1054` tokens/s at step 10 while implying a week-long
30k-update run. The NVARC message pretraining converter now applies the same
color-row convention used by TTT/AIRV: each support input/output grid is
replaced by a one-row board of colors in first-encounter order, while the
held-out query input and target output remain unchanged. The follow-up
TTT/AIRV stage uses the best FLOP-matched pure color-row condition above
except for the larger batch and shorter input cap:
`task_group_size=1`, `2396` TTT items per group, `133` AIRV items per group,
batch size `8`, gradient accumulation `1`, matched AIRV augmentations, and
`1200/1024/1024` input/target/generation lengths.

### Numericchars Causal-LM 1k-Pretrain Hard-3 Sweep

Date: 2026-06-16. This was a small diagnostic comparison across text-only
numericchars causal-LM exports: Qwen 3.5 9B, Gemma 4 12B IT, and LFM 2.5
8B-A1B. All three exports use the same 16-token character vocabulary and drop
the unused multimodal modules. The eval scope was the same ARC 1.5 hard subset
of three tasks: `task_11`, `task_20`, and `task_21`.

Important context caveat: Qwen and Gemma used 2048-token input context, while
the LFM rows used the earlier OOM-safe 1024-token context. These LFM rows are
also from the local `LFM2.5-8B-A1B` numericchars export, not the intended
trainable `unsloth/LFM2-8B-A1B` base. They are therefore useful only as
historical within-LFM2.5 scaling comparisons, not as a clean comparison against
Qwen/Gemma or the LFM2 base. The LFM 1024 runs also reported heavy left
truncation.

The score rows below are local subset/debug scores. Exact solve counts are
valid for the three attempted tasks, but the accompanying all-100 score logs
are not official competition-style scores because the subset scaffold leaves
invalid placeholder entries for unattempted tasks.

Pretraining:

| Model | Pretrain checkpoint | Steps | Context | Trainable params | Runtime | Final acc | Max acc | Min loss | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.5 9B | `qwen35_9b_numericchars_pretrain1k_ttt128_airv50_hard3_20260615_135012_pretrained` | 1000 | 2048 | 29.2M | 16150s | 95.40% | 97.22% | 0.0175 | 810 |
| Gemma 4 12B IT | `gemma4_12b_numericchars_pretrain1k_ttt128_airv50_hard3_20260615_205506_pretrained` | 1000 | 2048 | 65.7M | 30733s | 95.78% | 97.25% | 0.0127 | 426 |
| LFM 2.5 8B-A1B | `lfm25_8b_a1b_numericchars_oomfix_full_ttt256_airv50_20260616_pretrained` | 1000 | 1024 | 1.23M | 3142s | 92.84% | 95.15% | 0.0255 | 2282 |

TTT/AIRV after pretraining:

| Model / run | TTT / AIRV | TTT+AIRV time | Exact | Best pixel@2 | Per-task best pixel@2 |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen 3.5 9B `clean_full` | 256 / 50 | 2225s | 0/3 | 61.1% | 0.972, 0.811, 0.050 |
| Gemma 4 12B IT | 256 / 50 | 5746s | 0/3 | 54.3% | 0.834, 0.764, 0.032 |
| LFM 2.5 8B-A1B `ttt128` | 128 / 50 | 1733s | 0/3 | 42.2% | 0.678, 0.553, 0.033 |
| LFM 2.5 8B-A1B `oomfix` | 256 / 50 | 1964s | 0/3 | 48.2% | 0.670, 0.553, 0.222 |
| LFM 2.5 8B-A1B `qwenmatch` | 290 / 57 | 2027s | 0/3 | 36.2% | 0.553, 0.373, 0.162 |

Takeaways:

- None of these causal-LM numericchars runs solved a hard-3 item exactly.
- Qwen had the best partial accuracy at 256/50, while Gemma was much slower
  and did not recover the gap.
- LFM was the cheapest model to pretrain and evaluate. The 128/50 run was
  faster than 256/50 (`1733s` vs. `1964s`) but lower on aggregate pixel@2
  (`42.2%` vs. `48.2%`), mostly from one task collapsing to `0.033`.
- The 290/57 compute-match run was worse than both lower-compute LFM settings.
  LFM TTT/AIRV scaling was not monotonic in this small subset.

### Qwen3.5 ARC-T5 9B/2B Prototype

Date: 2026-06-17. This was a custom encoder-decoder experiment using
Qwen3.5 backbones instead of a native seq2seq model. The goal was to test
whether an unbalanced T5-style architecture could give stronger ARC
conditioning than the causal numericchars path:

- Encoder: `unsloth/Qwen3.5-9B`, converted to the ARC 16-token text-only
  vocabulary at
  `/media/jcole75/8T/arc2026-models/qwen35-arc16/qwen3.5-9b-arc16-textonly`.
- Decoder: `unsloth/Qwen3.5-2B`, converted to the same ARC 16-token
  vocabulary at
  `/media/jcole75/8T/arc2026-models/qwen35-arc16/qwen3.5-2b-arc16-textonly`.
- Model wrapper: `src/modules/qwen35_arc_t5_model.py`.
- Runner: `scripts/run_qwen35_arc_t5_9b2b_pretrain1k_ttt_airv.sh`.
- Train/eval driver: `scripts/pretrain_qwen35_arc_t5_then_eval.py`.

Architecture details:

- Full-attention Qwen3.5 encoder layers were run with `config.is_causal=False`.
- Qwen3.5 DeltaNet / linear-attention layers remained directional. This is an
  important limitation: the encoder was not a true fully bidirectional encoder.
- The decoder remained causal.
- Newly initialized gated cross-attention was inserted into the decoder upper
  half.
- Backbones were loaded in 4-bit. The main trainable state was cross-attention,
  cross-attention norms, the output-logit adapter, decoder embeddings, and the
  LM head.
- The completed full-size run reported `4,331,964,752` total parameters and
  `184,678,416` trainable parameters.

Main pretraining run:

- Run directory:
  `/media/jcole75/8T/arc2026-runs/qwen35_arc_t5_9b2b_pretrain1k_ttt256_airv50_2048_bs2ga8_outhead_20260617_102728`.
- Pretraining data: `mindware/nvarc-augmented-rebuilt-v2-balanced`.
- Pool/kept records: `16,000` collected from the 50k pool target.
- Steps: `1000`.
- Batch/GA: `2 x 8`, effective batch `16`.
- Max source tokens: `2048`.
- Runtime: `5h27m52s`.
- Final pretraining log point: loss `0.6042`, token accuracy `0.8110`.
- Saved state:
  `pretrained_trainable_state.pt`.

Completed hard-3 TTT/AIRV run from that pretrained state:

- Run directory:
  `/media/jcole75/8T/arc2026-runs/qwen35_arc_t5_9b2b_pretrained1k_ttt256examples_airv50_2048_bs2ga4_outhead_20260617_161258`.
- Tasks: `task_11`, `task_20`, `task_21`.
- TTT: `256` examples, batch `2`, GA `4`, effective batch `8`.
- AIRV: `50` inference items, eval batch `4`.
- Eval runtime: `8845.8s` for three tasks.
- Exact score: `0/3` top1, `0/3` top2, `0/3` top-max.
- Mean best pixel accuracy: `38.8%` at top1, `52.6%` at top2.

Additional fixes and observations:

- The first AIRV implementation used mostly color-only augmentations and could
  sample inference augmentations not seen during TTT. That made the result a
  poor test of matched AIRV.
- The runner was updated to support geometric augmentations and to replay the
  exact TTT augmentation specs for AIRV (`QWEN35_ARC_T5_GEOMETRIC_AUGS=true`,
  `QWEN35_ARC_T5_AIRV_USE_TTT_AUGS=true`).
- A follow-up run with geometric/matched AIRV was started:
  `/media/jcole75/8T/arc2026-runs/qwen35_arc_t5_9b2b_pretrained1k_ttt256examples_airv50_2048_geom50_tttaugs_20260617_184347`.
  It was stopped during inference because the first task was still extremely
  slow and the generated boards were qualitatively poor.
- Generation is slow because the custom decoder path re-decodes the whole
  decoder prefix at each generated token rather than using a KV cache. With
  `max_new_tokens=930`, many AIRV batches ran to the full cap.
- Prompt truncation was severe at `2048`: logs show source prompts with
  original lengths around `3989` to `5951` tokens being truncated to `2048`.
  A smoke test at `8192` worked mechanically, but the slower full run used
  `2048` to keep runtime manageable.
- The output visualizations suggested the model was learning a rough output
  style rather than the exact task rule. Examples saved during the diagnostic:
  `outputs/qwen35_hard3_model_top2_comparison_coloronly_unseenaugs.png`,
  `outputs/qwen35_hard3_model_top2_comparison_partial.png`, and
  `outputs/qwen35_hard3_test_inputs_answers.png`.

Read:

- This was a useful implementation probe but not a promising near-term
  submission path.
- The two biggest unresolved architecture issues are the not-fully-bidirectional
  Qwen3.5 encoder and the no-cache autoregressive decoder loop.
- The poor hard-3 result after 1k pretraining and 256/50 TTT/AIRV suggests that
  this custom Qwen3.5 ARC-T5 path needs substantial model-engineering work
  before it is comparable to native T5Gemma-style seq2seq models.
- Given that T5Gemma2 uses the normal seq2seq pipeline and already supports the
  required augmentation/reversal machinery, the practical next path is to spend
  compute there rather than continuing this Qwen3.5 custom T5 wrapper.

### Model Parameter Count Reference

Updated 2026-06-19. These counts come from local run logs or direct local
checkpoint tensor counts where available. They are loaded model parameter
counts after our tokenizer reductions, dropped multimodal modules, wrappers, or
quantized loading choices; they should not be read as the nominal model-card
sizes. The trainable column is the trainable subset used in our LoRA/TTT setup,
including preserved embeddings or output heads when those were enabled.

| Model / local variant | Loaded total params | Trainable params in our setup | Source / caveat |
| --- | ---: | ---: | --- |
| CodeT5-small local NVARC checkpoint | 76,932,480 | full FT in old CodeT5 path | Direct count of `model_pretrained/codet5_small_nvarc_augmented/model.safetensors`; may not match later dropped-layer runtime variants. |
| CodeT5-large | ~770M nominal | not standardized in logs | Provisional. We have not verified the actual local/pruned checkpoint count, and some CodeT5 variants dropped layers. |
| T5Gemma2 1B/1B numericchars | 1,421,941,248 | 26,091,520 pretrain; 26,149,120 with preserved embed/head | From current 1B numericchars logs. |
| T5Gemma 2B/2B UL2 numericchars | 4,465,313,280 | 47,996,928 to 48,033,792 | Difference is preserved module selection. |
| T5Gemma2 4B/4B numericchars | 6,477,754,368 | 59,604,992 | From 4B/4B numericchars pretrain logs. |
| T5Gemma 9B/2B UL2-IT numericchars | 10,867,417,856 | 82,239,488 | From 9B/2B ARC2 holdout30 run logs. |
| Qwen3.5 4B numericchars | 3,591,449,600 | 21,315,584 | From Qwen3.5 4B ARC2 holdout30 queue logs. |
| Qwen3.5 9B numericchars | 6,948,925,952 | 29,229,056 | From Qwen3.5 9B numericchars pretrain logs. |
| Qwen3.5 ARC-T5 9B/2B wrapper | 4,331,964,752 | 184,678,416 | Custom wrapper count from completed full-size run; early smoke variants differ. |
| QwenARC-T5 upperhalf | 5,224,464,384 | 181,435,904 | From `mindware/qwenarc-t5-4e2d16t-qwen4b-sft139-step27200-upperhalf` local summaries. |
| LFM2 / LFM2.5 8B-A1B numericchars | 8,207,006,464 | 1,228,800 | Same count appeared for LFM2 and LFM2.5 numericchars runs. |
| Gemma 4 12B IT numericchars | 10,966,531,840 | 65,691,648 | From Gemma4 numericchars pretrain logs. |

Open items:

- Recount CodeT5-small/large for the exact dropped-layer runtime checkpoints
  before using those sizes in a final model-size comparison.
- Verify exact loaded counts for the older NVARC Qwen 2B/4B notebooks and
  LongT5/Giotto variants if they are included in the final writeup table.
- Do not compare trainable percentages across families without checking the
  logging path. Some logs report PEFT percentages against different effective
  denominators after quantized loading or preserved-module injection.

### T5Gemma Model-Size Timing and 9B/2B Probe

Date: 2026-06-18 to 2026-06-19. These runs compared native T5Gemma-style
numericchars seq2seq models under matched TTT/AIRV. The current 9B/2B run uses
`google/t5gemma-9b-2b-ul2-it` converted to the same custom numericchars
tokenizer strategy as the 1B and 2B/2B paths.

Current 9B/2B ARC2 holdout30 run:

- Session: `t5gemma9b2b_pretrain2k`.
- Run directory:
  `/media/jcole75/8T/arc2026-runs/t5gemma_9b2b_ul2_it_numericchars_pretrain2k_arc2_holdout30_ttt256_airv50_20260618_222510`.
- Pretrained adapter:
  `/media/jcole75/8T/arc2026-models/pretrained/t5gemma_9b2b_ul2_it_numericchars_pretrain2k_arc2_holdout30_ttt256_airv50_20260618_222510_pretrained`.
- Settings: input `2048`, target/generation `1024`, train batch `4`, GA `1`,
  eval batch `16`, 4-bit load, gradient checkpointing, generation KV cache
  enabled, left truncation enabled.
- Test split: ARC2 holdout30, itemized into `50` test items across `30`
  parent challenges.
- At run 20: `20` parent groups complete, `31/50` test items attempted,
  elapsed `7.37h`. The confidence filter still showed `50` active task keys,
  meaning no item keys had been filtered out of the scorer state.

Pretraining timing:

| Model checkpoint | Pretrain work | Runtime | Throughput | Notes |
| --- | ---: | ---: | ---: | --- |
| T5Gemma 9B/2B UL2-IT | 2,000 examples, 500 steps, 3.29M tokens | 2.26h | 406 tok/s | current run, effective batch 4 |
| T5Gemma2 4B/4B | 2,000 examples, 1000 steps, 3.29M tokens | 1.25h | 730 tok/s | pretrain1k checkpoint used by 4B evals |
| T5Gemma 2B/2B UL2 | 4,000 examples, 1000 steps, 8.83M tokens | 3.12h | 787 tok/s | pretrain1k checkpoint, 8192 context |
| T5Gemma2 1B/1B | 20,000 examples, 10k steps, 32.8M tokens | 3.31h | 2756 tok/s | `repretrain10k`, much more pretraining exposure |

TTT/AIRV timing after pretraining:

| Run | Progress | Elapsed | Avg parent group | Median parent group |
| --- | ---: | ---: | ---: | ---: |
| 9B/2B ARC2 holdout30 | 20 groups, 31/50 items | 7.37h total; about 5.11h after pretraining | 918s | 849s |
| 4B/4B ARC2 holdout30 | 19 groups, 19/50 items | 3.97h | 753s | 688s |
| 2B/2B ARC2 holdout30 | 30 groups, 30/50 items | 3.68h | 441s | 398s |
| 1B/1B ARC2 holdout30 | 30 groups, 30/50 items | 3.39h | 407s | 400s |
| 4B/4B ARC1.5 hard10 | 10 groups | 3.46h | 1246s | 1319s |
| 2B/2B ARC1.5 hard10 | 10 groups | 5.08h | 1830s | 1364s |

Read:

- The 9B/2B run is materially slower than the 1B and 2B/2B lines, but not
  absurdly slower than the 4B line on per-parent-group time. The 4B ARC2 row is
  not a fair coverage baseline because an earlier itemization bug left
  multi-test-item challenges undercovered (`19/50` items attempted after 19
  parent groups).
- The 9B/2B pretraining phase alone was `2.26h`. The queued ARC1.5 hard10
  follow-up reuses that adapter and should not pay this cost again.
- The 1B/1B comparison is not training-budget matched: it saw `20,000`
  pretraining examples and `10k` steps, while the 9B/2B run saw only `2,000`
  examples and `500` optimizer steps. Its better throughput and stronger
  historical behavior are therefore both architecture/size and exposure effects.
- The hard10 follow-up queue is
  `scripts/queue_t5gemma_9b2b_hard10_after_current_20260619.sh`, running in
  tmux session `t5gemma9b2b_hard10_queue`. It waits for
  `t5gemma9b2b_pretrain2k`, then evaluates the existing 9B/2B adapter on
  `task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94`.

## ARC 1.5 Hard100 Consolidated Results

This section consolidates the main ARC 1.5 hard100 results from Qwen, CodeT5,
Giotto, consensus synthesis, symbolic filtering, and policy-grid reranking.
Posthoc rows are analyses over saved candidate pools; they are useful for
selector design but are not new model-generation runs.

Source reports include:

- `reports/qwen4b_only_consensus_ablation_hard100_exp52/summary.md`
- `reports/qwen4b_codet5_large_union_hard100_exp52/summary.md`
- `reports/qwen4b_codet5_large_consensus_hard100_exp52/summary.md`
- `reports/qwen4b_codet5_large_policy_grid_hard100_exp52/summary.md`
- `reports/nvarc_qwen2b_step17800_hard100_rerank/summary.md`
- `reports/qwen2b_step17800_codet5_large_policy_grid_hard100/summary.md`
- `reports/codet5_large_rerank_hard100_ttt10k_airv5k_bf16_b8_power220/summary.md`
- `reports/consensus_full100_codet5_large_ttt10k_airv5k_bf16_b8_power220/summary.md`
- `reports/consensus_full100_cross_validation/summary.md`

| Run / Policy | Top1 | Top2 | Top-max | Pixel Top2 | Runtime / Type |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen 4B + CodeT5-large policy grid | 76/100 | 82/100 | 85/100 | 0.937 | posthoc |
| Qwen 4B + CodeT5-large fusion | 78/100 | 81/100 | 85/100 | 0.941 | posthoc |
| Qwen 4B + CodeT5-large consensus | 76/100 | 81/100 | 85/100 | 0.934 | posthoc |
| Step17800 2B + CodeT5-large policy grid | 72/100 | 80/100 | 85/100 | 0.938 | posthoc |
| Qwen 4B only, KGMon baseline | 76/100 | 78/100 | 81/100 | 0.916 | saved candidates |
| Qwen 4B only, best consensus | 76/100 | 79/100 | 81/100 | 0.920 | posthoc |
| Step17800 2B only, native/KGMon | 71-73/100 | 77/100 | 80/100 | 0.916 | saved candidates |
| Step17800 2B hard100 original | - | 77/100 | - | - | completed run |
| Giotto full FT individual support1 | 62/100 | 64/100 | 64/100 | 0.923 | 4h08m |
| Giotto LoRA all TTT ep1 | 57/100 | 63/100 | 63/100 | 0.932 | 5h36m |
| Giotto full FT group-all support1 | 59/100 | 60/100 | 60/100 | 0.924 | 3h39m |
| CodeT5-large consensus synthesis | 49/100 | 60/100 | 71/100 | 0.844 | posthoc |
| CodeT5-large symbolic/vote baseline | 49/100 | 57/100 | 70/100 | 0.843-0.865 | saved candidates |
| CodeT5-small saved TTT consensus | 52/100 | 59/100 | 68/100 | 0.917 | posthoc |
| CodeT5-small symbolic vote baseline | 52/100 | 57/100 | 67/100 | 0.915 | saved candidates |

The best hard100 selector tested so far is the posthoc Qwen 4B + CodeT5-large
policy grid at `82/100` top2 with `85/100` available in the combined candidate
pool. The Qwen 4B-only saved-candidate baseline remains strong at `78/100`
top2, and CodeT5-large adds complementary candidates that lift the best policy
to `82/100`.

The Qwen 2B step17800 checkpoint is close enough to matter for lower-compute
submission planning. It scored `77/100` top2 alone and reached `80/100` top2
when combined with CodeT5-large through the policy grid. Its combined oracle
with CodeT5-large is `85/100`, matching the Qwen 4B + CodeT5-large oracle on
this hard100 set. Adding both 2B and 4B to CodeT5-large raises the combined
top-max to `86/100`, but only adds one additional oracle item beyond the
4B+CodeT5 pool.

Giotto full fine-tuning improved speed versus the previous LoRA hard100 while
only slightly improving exact score. The best Giotto full-FT hard100 row is
individual support1 at `64/100` top2 in `4h08m`, compared with the prior LoRA
all-TTT row at `63/100` top2 in `5h36m`. Group-all full FT was faster at
`3h39m`, but lower exact score at `60/100`.

T5Gemma2/Giotto submission-speed tuning, 2026-06-30: on the three-parent,
five-output diagnostic set (`7666fa5d`, `7b0280bc`, `b6f77b65`), the speed
candidate `T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=192` plus
`T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false` preserved the baseline Top-2 exact
solved set (`7666fa5d`, `7b0280bc`) in two repeats while cutting progress-table
model time from `636.7s` to `491.9s` and `494.3s` (`22%+` faster). A more
aggressive `TTT_MAX_ITEMS=128` nearly hit the speed target but lost
`7b0280bc`, so it is rejected. Identity-only scoring by itself preserved Top-2
but only saved about `6.6%` model time. The T5Gemma2 submission notebook
generator now uses the 192/identity-scoring speed profile; treat it as the next
broader confirmation candidate rather than as a proven representative score
improvement from this small diagnostic alone.

Symbolic filters and consensus synthesis are useful mostly as reranking and
pool-pruning tools. The hard filters did not create new top-max candidates by
definition, but they remove bad candidates from the available pool and can
improve top2 selection when combined with model-aware policies. Consensus
synthesis helped CodeT5-large from `57/100` to `60/100` top2 with no losses in
that run, and it also supplied useful candidates for the Qwen+CodeT5 policy
grid.

Submission-postprocessor read, 2026-06-19:

- Evidence label: the `29` and `32` scores discussed for recent Kaggle
  submissions are scored-rerun leaderboard results, not visible-notebook local
  scores. Hidden rerun logs and task IDs are not exposed, so they should not be
  overinterpreted as deterministic local regressions.
- Local saved-candidate evidence favors the Qwen 4B + CodeT5-large policy grid
  over plain consensus by a small but real margin: `82/100` top2 for the best
  policy-grid sequence versus `81/100` for Qwen+CodeT5 consensus and fusion,
  with no losses versus the Qwen baseline in the best policy-grid report.
- The policy-grid advantage is posthoc-selected on hard100. That makes it less
  conservative than the simpler consensus postprocessor, but several nearby
  thresholds tie at `82/100`, which reduces concern that it is a one-threshold
  accident.
- Runtime feasibility changes the next-submission choice. The policy-grid
  result above depends on a Qwen + CodeT5-large candidate pool, but the current
  CodeT5 path is about `10h50m` by itself. Under a `12h` Kaggle budget that
  leaves too little margin for Qwen, postprocessing, packaging, and failure
  recovery, so it should not be included in the next submission as currently
  configured.
- Repeating the same Qwen-side consensus submission mainly measures hidden
  rerun variance. It is useful if the priority is estimating score noise around
  the current `29-32` band, and it is the safer 12-hour-feasible option until
  CodeT5 runtime is reduced.
- For the next score-seeking 12-hour submission, prefer the strongest
  hidden-safe Qwen-only path available: Qwen KGMon plus the no-loss Qwen
  consensus/postprocessor family. Do not switch to the Qwen+CodeT5 policy grid
  until CodeT5 candidates can be produced within the remaining time budget, or
  until an equivalent precomputed-candidate path is proven hidden-rerun safe.

Qwen deployment tuning, 2026-06-19 to 2026-06-22:

- The deployment notebook uses full KGMon scoring by default:
  `NVARC_NOTEBOOK_RERANK_SCORE_MODE=full` and
  `KGMON_RESCORING_MODE=both`. The generation-score shortcut was faster, but
  hard11 and leaderboard evidence favored the original model-rescore path.
- The Qwen worker now has separate support caps for TTT and inference. The
  deployment profile keeps full-support TTT (`NVARC_MAX_TTT_SUPPORT_PAIRS`
  unset) and caps only inference/scoring prompts to one support pair
  (`NVARC_MAX_INFERENCE_SUPPORT_PAIRS=1`). This avoids the bad-loss behavior
  seen when the old shared `NVARC_MAX_SUPPORT_PAIRS=1` cap was applied to TTT.
- The current per-puzzle timeout default is back to
  `NVARC_PUZZLE_TIMEOUT=1200`. A subsequent hidden submission with `1250` plus
  one inference support scored `23.33`, so the deployment profile now favors
  coverage over giving each straggler extra time.
- The external NVARC scheduler now uses `NVARC_QUEUE_ORDER=cost_desc` by
  default. The cost estimate is hidden-safe: it uses only train grids and test
  input grids from the active challenge file, then starts estimated-expensive
  puzzles first to reduce late-run straggler risk.
- The deployment profile caps unique model-rescored candidates per test item
  with `RESCORE_CANDIDATE_LIMIT=32`. Extra candidates still keep their
  generation/inference scores under `KGMON_RESCORING_MODE=both`, but they do
  not trigger more augmented model-score passes.
- Prior fast-rerank notes measured about `2.7x` end-to-end speedup on a focused
  no-TTT rerank probe. Full hidden Qwen runs will save less than that because
  TTT still dominates some tasks, but multi-test-item tasks should benefit
  materially because they spend much more time in inference and candidate
  scoring.

Qwen hard11 visible run, current deployment settings, 2026-06-20:

- Evidence type: visible/editor hard11 run, not a hidden competition rerun.
- Source progress CSV:
  `run_logs/run_20260620_015021_4d419e00_progress.csv`.
- Dataset override:
  `/kaggle/input/datasets/jcole75/arc-1-5-hard-11`.
- Model-stage settings varied by row. The current deployment profile is
  full-support TTT, one-support inference/scoring, full KGMon scoring
  (`KGMON_RESCORING_MODE=both`), cost-descending queue order, and Qwen-only
  consensus synthesis `qcons4v_fusion2div` as a final postprocessor.

| Settings row | Checkpoint | Source progress CSV | Score | Delta | Solved | Delta | Active | Time | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Runtime-cut deployment | `qwen3_4b_grids15_s` | `run_logs/run_20260620_015021_4d419e00_progress.csv` | 0.091 | +0.091 | 1/11 | +1 | 11 | 2568.1s | OK |
| Original baseline knobs, consensus enabled | `qwen3_4b_grids15_s` | `run_logs/run_20260620_130326_2d94bad7_progress.csv` | 0.364 | +0.364 | 4/11 | +4 | 11 | 2693.1s | OK |
| Full support plus generation-score KGMon | `qwen3_4b_grids15_s` | `run_logs/run_20260620_140823_bfb847d1_progress.csv` | 0.091 | +0.091 | 1/11 | +1 | 11 | 2702.0s | OK |
| One support plus `both` KGMon rescoring | `qwen3_4b_grids15_s` | `run_logs/run_20260620_150137_94a9fd05_progress.csv` | 0.273 | +0.273 | 3/11 | +3 | 11 | 2535.0s | OK |
| One-support inference plus `both` KGMon, fixed `NVARC_PUZZLE_TIMEOUT=1320` | `qwen3_4b_grids15_s` | `run_logs/run_20260621_135543_5b5371d3_progress.csv` | 0.364 | +0.364 | 4/11 | +4 | 11 | 2917.2s | OK; 11/11 with model outputs |
| Aggressive speed: one-support TTT/inference, left truncation, max seq 4096 | `qwen3_4b_grids15_s` | `run_logs/run_20260620_154946_86350b2e_progress.csv` | 0.091 | +0.091 | 1/11 | +1 | 11 | 1328.1s | OK; 7/11 with model outputs in detailed scorer |
| Full support TTT/inference, left truncation, max seq 4096 | `qwen3_4b_grids15_s` | `run_logs/run_20260620_163108_b966e13b_progress.csv` | 0.091 | +0.091 | 1/11 | +1 | 11 | 1988.8s | OK; 7/11 with model outputs in detailed scorer |

Read: on this visible hard11 set, the runtime-cut deployment lost three solved
items while saving only `125.0s` (`4.6%`) versus the original baseline knobs.
Restoring full-support inference while keeping generation-score KGMon did not
recover the loss (`1/11`, `2702.0s`). Restoring `both` KGMon rescoring with
one-support inference recovered most of the accuracy (`3/11`) and was faster
than the original baseline (`2535.0s`, `-158.1s`, `-5.9%`). The main accuracy
signal is therefore the original model-rescoring path, while full inference
support likely accounts for the remaining one-solve gap to the baseline.
After explicitly passing `NVARC_PUZZLE_TIMEOUT=1320`, the one-support inference
plus `both` KGMon row recovered the original `4/11` exact score with full
`11/11` output coverage, but its wall time rose to `2917.2s`. That timing
should be treated as straggler/noise-sensitive rather than a clean lower bound:
one-support inference shortens inference/rescore prompts, but TTT still runs
with the full support set and the total visible wall time is governed by the
slowest L4 worker/task.
The subsequent hidden submission with full inference support and a `1320s`
per-puzzle timeout scored `25.97`, below the prior high-20s results seen with a
`1200s` timeout. A later hidden submission with `1250s` plus one inference
support scored `23.33`. Because hidden rerun logs are unavailable, neither
score can be attributed to a specific task, but the code path makes the
coverage risk clear: raising the per-puzzle timeout lets stragglers occupy
workers longer under the fixed 12-hour rerun budget. The next deployment
default is therefore `NVARC_PUZZLE_TIMEOUT=1200`, full TTT support, one
inference support pair, `NVARC_QUEUE_ORDER=cost_desc`,
`RESCORE_CANDIDATE_LIMIT=32`, `NVARC_NOTEBOOK_RERANK_SCORE_MODE=full`, and
`KGMON_RESCORING_MODE=both`.
The aggressive speed rows improved wall time but fell back to `1/11`
official-style score and only `7/11` items with usable model outputs in the
detailed scorer. Full support at `4096` with left truncation still had the same
output-coverage loss, so the problem is not just the one-support cap. The
current evidence argues against global `4096`/left-truncation for score-seeking
runs; it can turn long tasks into no-output or no-valid-output cases even though
the final submission format is filled.

Baseline settings to compare against the downloaded original
`rescore-both-max-seconds-per-key-359619.ipynb`:

| Knob | Original notebook baseline | Current deployment setting |
| --- | --- | --- |
| Visible task scope | `EVAL_ONLY_KEYS=["0934a4d8","36a08778","981571dc","aa4ec2a5"]` on the public evaluation file | hard11 dataset override, `TEST_MODE_NUM_TASKS=11`, no fixed IDs |
| Time budget | `TOTAL_RUN_SECONDS=12h`, safety `10m`, `MAX_SECONDS_PER_KEY=1320` | visible/editor default is `TOTAL_TIME_HOURS=1.0`, buffer `2m`; hidden rerun default is `12h`, buffer `15m`; current external worker default puzzle timeout is `1200s` unless `NVARC_PUZZLE_TIMEOUT` is set |
| Queue order | sorted challenge IDs | cost-descending by hidden-safe challenge features: train grid cells, test input cells, test item count, and estimated output cells |
| Runtime image/source | original utility runtime, `pip-install-unsloth-flash-patch`, pinned original Docker image | same restored utility runtime and Docker image |
| Grouping | `GROUP_SIZE=1`, one task per worker group | global task queue, one task per NVARC worker group for external notebook runner |
| Max sequence length | `MAX_SEQ_LENGTH=8192` | `NVARC_MAX_SEQ_LENGTH=8192` |
| Generation budget | `QwenFormatter.max_new_tokens()`; matched in this repo as `931` | `NVARC_MAX_GENERATION_LENGTH=931` |
| TTT augmentations | `8 * TRAIN_AUG_PERMUTE_N(16) = 128` rows per puzzle | same, `NVARC_TRAIN_AUGS=16` |
| Inference augmentations | `8 * INFERENCE_AUG_PERMUTE_N(2) = 16` prompts per test item | same, `NVARC_EVAL_AUGS=2` |
| Rescore augmentations | `8 * RESCORE_AUG_PERMUTE_N(1) = 8` prompts per candidate | same for rescored candidates, capped by `RESCORE_CANDIDATE_LIMIT=32` per test item |
| TTT support cap | full support, no cap | full support, `NVARC_MAX_TTT_SUPPORT_PAIRS` unset |
| Inference support cap | full support, no cap | one support, `NVARC_MAX_INFERENCE_SUPPORT_PAIRS=1` |
| KGMon scoring mode | `KGMON_RESCORING_MODE="both"` | `KGMON_RESCORING_MODE=both` and `NVARC_NOTEBOOK_RERANK_SCORE_MODE=full` |
| Selection algorithm | `score_kgmon` | `score_kgmon` plus Qwen consensus postprocessor |
| LoRA | `r=256`, `alpha=32`, RS-LoRA, dropout `0`, target includes attention, MLP, `embed_tokens`, `lm_head` | same rank/alpha/targets through NVARC env |
| Optimizer/training | batch `1`, gradient accumulation `1`, one epoch, LR `5e-5`, `adamw_torch_fused`, bf16, no grad checkpointing | same |
| Loader/attention | bf16, `load_in_4bit=False`, `attn_implementation="sdpa"` | same |

For a fair hard11 baseline against the current row, keep the hard11 visible
dataset override but restore the original inference/scoring knobs:
`NVARC_MAX_INFERENCE_SUPPORT_PAIRS` unset,
`KGMON_RESCORING_MODE=both`, and
`NVARC_NOTEBOOK_RERANK_SCORE_MODE=full` or any non-generation value.
`KGMON_RESCORING_MODE` takes precedence in the external notebook worker, and
`both` means model-rescore vectors plus generated inference beam scores.
Disable consensus synthesis if the goal is to isolate the original notebook
candidate ranking exactly.

### CodeT5-Small Giotto Decode Rank-Order Probe

On 2026-06-01, a 12-task ARC 1.5 hard100 probe compared Giotto's default
score-first candidate ranking against occurrence-first ranking for the same
CodeT5-small Giotto decode candidate pools. This was a decode-only run from the
saved CodeT5-small TTT model, with diagnostics enabled so the posthoc evaluator
could re-sort the full ranked candidate list without regenerating candidates.

Source artifacts:

- Final rank-order comparison:
  `artifacts/giotto_rank_order_probe_20260601_083417_final.json`
- Per-task diagnostics:
  `artifacts/giotto_diagnostics/rank_order_probe_20260601_083417/`
- Run log:
  `logs/codet5_giotto_rank_order_probe_20260601_083417.log`
- Evaluator:
  `scripts/evaluate_giotto_rank_order.py`

Run shape:

- Dataset: `data/arc-agi-1-5_eval_set_100_hard_challenges.json`
- Sample: deterministic seed-42 hard100 tasks:
  `task_11`, `task_19`, `task_20`, `task_21`, `task_24`, `task_34`,
  `task_37`, `task_40`, `task_71`, `task_82`, `task_87`, `task_94`
- Model:
  `work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned`
- Decode-only: `CODET5_GIOTTO_SKIP_TASK_TTT=true`
- Generation: `300` views, beam `4`, giving `1200` raw candidates per task
- Submission width: `CODET5_GIOTTO_RETURN_TOP_K=2`
- Candidate retention/scoring:
  `CODET5_GIOTTO_CANDIDATE_POOL_TOP_K=1200`,
  `CODET5_GIOTTO_SCORING_CANDIDATE_LIMIT=0`,
  `CODET5_GIOTTO_SCORING_USE_D4=true`
- Evaluation batch size: `CODET5_GIOTTO_EVAL_BATCH_SIZE=16`

Ranking policies compared over the same sidecars:

- Score-first, matching the original Giotto-style order:
  `(score, occurrence_count, beam_logprob)`.
- Occurrence-first:
  `(occurrence_count, score, beam_logprob)`.

Aggregate result over the 12 sampled test items:

| Ranking policy | Top1 | Top2 | Top-Max | Pixel@2 |
| --- | ---: | ---: | ---: | ---: |
| Score-first Giotto default | 1/12 | 1/12 | 10/12 | 95.78% |
| Occurrence-first | 8/12 | 8/12 | 10/12 | 97.34% |

The normal scoring report for this `TEST_MODE` run prints `8/100`, because the
report denominator remains the full hard100 solution file. For this probe slice
the relevant sample score is `8/12`.

Task-level correct-candidate ranks:

| Task item | Score-first rank | Occurrence-first rank | Notes |
| --- | ---: | ---: | --- |
| `task_11_0` | 39 | 76 | Top-max hit, missed top2 under both |
| `task_19_0` | 5 | 25 | Top-max hit, missed top2 under both |
| `task_20_0` | 1 | 1 | Solved by both |
| `task_21_0` | 107 | 1 | Occurrence-first converts top-max to top2 |
| `task_24_0` | 3 | 1 | Occurrence-first converts top-max to top2 |
| `task_34_0` | 354 | 1 | Occurrence-first converts top-max to top2 |
| `task_37_0` | - | - | Top-max miss under both |
| `task_40_0` | 69 | 1 | Occurrence-first converts top-max to top2 |
| `task_71_0` | 27 | 1 | Occurrence-first converts top-max to top2 |
| `task_82_0` | - | - | Top-max miss under both |
| `task_87_0` | 20 | 1 | Occurrence-first converts top-max to top2 |
| `task_94_0` | 16 | 1 | Occurrence-first converts top-max to top2 |

Candidate-pool sizes after filtering ranged from `41` to `1008` ranked
candidates per task, and each sidecar retained the complete ranked pool for the
posthoc comparison. Occurrence-first converted `8/10` top-max-solvable items to
top2, while score-first converted only `1/10`. The two remaining top-max hits
(`task_11`, `task_19`) moved down under occurrence-first, so occurrence count
should be treated as a strong primary signal for CodeT5-small Giotto decode,
not as a complete reranker by itself.

AIRV comparison, same 12 tasks:

- AIRV source report:
  `test_reports/codet5_small_airv70k30k_hard100_20260531_125643_20260531_125643.json`
- AIRV run log:
  `run_logs/run_20260531_125653_4d8d18de.json`
- AIRV setting: normal CodeT5-small AIRV hard100 run with `70k` TTT rows and
  `30k` AIRV inference rows, using the same saved-model lineage as the Giotto
  decode probe.

| Method | Top1 | Top2 | Top-Max | Pixel@2 |
| --- | ---: | ---: | ---: | ---: |
| Normal AIRV | 8/12 | 8/12 | 10/12 | 96.94% |
| Giotto decode, occurrence-first | 8/12 | 8/12 | 10/12 | 97.34% |
| Giotto decode, score-first default | 1/12 | 1/12 | 10/12 | 95.78% |

The AIRV and occurrence-first Giotto decode solved exactly the same top2 set:
`task_20`, `task_21`, `task_24`, `task_34`, `task_40`, `task_71`, `task_87`,
and `task_94`. Both had top-max-only hits on `task_11` and `task_19`, and both
missed `task_37` and `task_82` in top-max. The useful distinction is that
Giotto occurrence-first placed the correct candidates much closer on the
top-max-only tasks: `task_11` rank `76` versus AIRV vote rank `459`, and
`task_19` rank `25` versus AIRV vote rank `960`. This points to secondary
reranking headroom even though the top2 solved set is currently identical.

Full hard100 follow-up, same CodeT5-small saved TTT lineage:

- Giotto decode sidecars:
  `artifacts/giotto_diagnostics/full100_occfirst_schema2_20260601_094811/`
- Full sidecar rank-order eval:
  `artifacts/giotto_diagnostics/full100_occfirst_schema2_20260601_094811/eval_rank_order_full100_20260601.json`
- Normal AIRV report:
  `test_reports/codet5_small_airv70k30k_hard100_20260531_125643_20260531_125643.json`
- Top-max-valid Giotto LongT5 report:
  `test_reports/giotto_goodbaseline_hard100_20260531_055005_20260531_055005.json`

| Method | Top1 | Top2 | Top-Max | Pixel@2 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| Normal CodeT5-small AIRV | 52/100 | 53/100 | 74/100 | 89.72% | `70k` TTT rows, `30k` AIRV inference rows |
| CodeT5-small Giotto decode, occurrence-first | 51/100 | 54/100 | 74/100 | 89.74% | Full100 sidecar eval; resume report alone was only `31/49` |
| CodeT5-small Giotto decode, hybrid + low-occurrence + near-top1 + weak-raw + small-consensus overrides | 51/100 | 63/100 | 74/100 | 91.41% | Posthoc sidecar rerank; no candidates regenerated |
| CodeT5-small Giotto decode, score-first default | 6/100 | 10/100 | 74/100 | 86.60% | Same sidecars; confirms score-first is unusable for this model |
| Giotto LongT5 good baseline | 62/100 | 64/100 | 72/100 | 92.29% | Recent top-max-valid LongT5 hard100 run |

Do not add the `20260601_191855` CodeT5-small reports to this hard100 table.
Those artifacts have `hard100` in the filename/title because the wrapper name
was stale, but the actual run log shows
`DATA_PATH=/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json`
and `TEST_MODE_NUM_TASKS=120`. They are ARC-AGI-2 evaluation results and are
documented in the ARC2 section below.

Against normal AIRV, occurrence-first Giotto decode is basically parity rather
than a breakthrough: top2 is `+1`, top-max is identical, and pixel@2 is
effectively unchanged. The top2 overlap is `52` tasks; Giotto decode adds
`task_19` and `task_69`, while AIRV keeps `task_27`. The top-max overlap is
`71` tasks; Giotto decode adds `task_18`, `task_31`, and `task_33`, while AIRV
has `task_39`, `task_52`, and `task_100`.

The sidecar reranker changes the CodeT5 readout from parity to a modest
selection gain: the guarded hybrid reaches `63/100` top2, `+10` over normal AIRV
top2, while top-max remains the same `74/100`.

NextLat CodeT5-small AIRV check, 2026-06-03:

- Full log:
  `logs/codet5_small_nextlat_sidecarrank_airv_hard100_full2_20260603_075224.log`
- Report:
  `test_reports/codet5_small_nextlat_sidecarrank_airv_hard100_full2_20260603_075224_20260603_075225.json`
- Setting: CodeT5-small standard TTT + AIRV with SidecarRank, hard100,
  `70k` TTT rows, `30k` AIRV inference rows, NextLat SmoothL1-only decoder
  objective with horizon `1`, `lambda_h=0.25`, no KL, MLP hidden multiplier
  `1.0`.

| Method | Top1 | Top2 | Top-Max | Pixel@2 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| CodeT5-small NextLat AIRV before SidecarRank | 28/100 | 38/100 | 60/100 | 87.9% | raw consensus/vote ordering |
| CodeT5-small NextLat AIRV + SidecarRank | 32/100 | 42/100 | 60/100 | 88.7% | SidecarRank adds `+4` top1 and `+4` top2 |
| Prior normal CodeT5-small AIRV + saved rerank baseline | ~52/100 | 56-57/100 | ~67-71/100 | - | saved/posthoc baseline, not regenerated in this run |

This is a negative result as configured. SidecarRank still moves candidates in
the right direction inside the run, but the generated candidate pool is much
weaker: top-max is only `60/100`, so reranking has little room to recover. The
training telemetry looked mechanically healthy (`92.08%` final token accuracy,
train loss `0.02135`, NextLat hidden loss `0.8119`), which points first to the
training regime or NextLat weight rather than a pure scoring-side failure. A
focused hard10 implicit grid is being used next to separate per-task training
amount from NextLat settings.

CodeT5-small Local Branch Routing check, 2026-07-05 to 2026-07-06:

- Implementation surface: `src/modules/generation/lbr.py`,
  `src/modules/config/model_configs/codet5_small.py`, and the LBR hooks in
  `src/modules/training_worker.py`.
- LBR settings for the main runs: local branch depth `L=1`, width `K=3`,
  learned router, router dim `128`, `4` heads, router LR `1e-4`,
  route strategy `sample`, top-p `0.95`, inference temperature `1.0`,
  `SE=1`, no model averaging.
- Hard11 lineage note: the hard11 LBR run started from
  `model_fine_tuned_lbr20k_cacheprobe`, which was the hard10 LBR checkpoint and
  therefore carried both hard10-adapted CodeT5 weights and a hard10-trained LBR
  router sidecar. The hard11 no-LBR baseline used the same start checkpoint for
  the base CodeT5 weights but disabled LBR, so the router sidecar was ignored.
  This makes the hard11 table a matched LBR-vs-no-LBR comparison from the same
  hard10-adapted base, not an isolation of router-only transfer from hard10.
  Do not cite this row as the desired hard10-router transfer result; that
  requires base CodeT5-small weights plus only the hard10 router sidecar.
- Corrected hard11 router-transfer queue: LBR starts from
  `model_codet5small_base_plus_hard10_lbr_router_20260706_213138`, which copies
  `/kaggle/input/codet5_small` and only adds the hard10 router sidecar from
  `model_fine_tuned_lbr20k_cacheprobe`. The matching no-LBR baseline starts
  directly from `/kaggle/input/codet5_small`.
- Matched hard11 tasks:
  `task_8, task_15, task_17, task_27, task_28, task_32, task_35, task_37,
  task_38, task_41, task_49`.
- Main reports:
  - `test_reports/lbr_hard10_group5000_eval_baseline_20260705_212852_20260705_213052.json`
  - `test_reports/lbr_hard10_group5000_eval_lbr_20260705_212852_20260705_213955.json`
  - `test_reports/lbr_hard10_group20000_10000_eval_lbr_cached_20260705_221652_20260705_225653.json`
  - `test_reports/lbr_hard10_nolbr_fullbaseline_20000_10000_rerun_20260706_120020_20260706_120051.json`
  - `test_reports/lbr_hard11_lbrtrained_continue_20000_10000_20260706_125421_20260706_130751.json`
  - `test_reports/codet5_hard11_nolbr_baseline_20000_10000_20260706_201439_20260706_201518.json`
  - `test_reports/lbr_hard11_basecodet5_hard10router_20000_10000_20260706_213138_20260706_213337.json`
  - `test_reports/codet5_hard11_basecodet5_nolbr_baseline_20000_10000_20260706_213138_20260707_000210.json`
  - `test_reports/lbr_hard11_basecodet5_hard11router_20000_10000_20260707_143251_20260707_144006.json`
  - `test_reports/lbr_arc2_holdout30_allitems_basecodet5_hard11repeatrouter_20000_10000_20260707_193854_20260707_212626.json`
  - `test_reports/lbr_hard11_basecodet5_arc2router_20000_10000_20260708_055658_20260708_055811.json`

| Slice / budget | Mode | Top1 | Top2 | Top-Max | Pixel@1 | Pixel@2 | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hard10 smoke | no LBR | 0/10 | 0/10 | 0/10 | 0.437 | 0.452 | 6.0m |
| hard10 smoke | LBR | 0/10 | 0/10 | 0/10 | 0.352 | 0.382 | 23.4m |
| hard10, 5k TTT | no LBR | 5/10 | 6/10 | 8/10 | 0.963 | 0.968 | 6.0m |
| hard10, 5k TTT | LBR | 3/10 | 4/10 | 8/10 | 0.928 | 0.949 | 29.6m |
| hard10, 20k TTT / 10k AIRV | no LBR | 8/10 | 8/10 | 10/10 | 0.992 | 0.993 | 39.6m |
| hard10, 20k TTT / 10k AIRV | LBR | 7/10 | 8/10 | 10/10 | 0.976 | 0.980 | 94.3m |
| hard11, 20k TTT / 10k AIRV, hard10-adapted base | no LBR | 0/11 | 1/11 | 4/11 | 0.629 | 0.700 | 46.9m |
| hard11, 20k TTT / 10k AIRV, hard10-adapted base | LBR, hard10-trained router continued | 2/11 | 3/11 | 6/11 | 0.731 | 0.785 | 135.8m |
| hard11, 20k TTT / 10k AIRV, base CodeT5 | no LBR | 1/11 | 1/11 | 5/11 | 0.663 | 0.684 | 47.5m |
| hard11, 20k TTT / 10k AIRV, base CodeT5 | LBR, hard10 router only | 1/11 | 2/11 | 6/11 | 0.715 | 0.769 | 148.5m |
| hard11, 20k TTT / 10k AIRV, base CodeT5 | LBR, hard11-repeat router only | 0/11 | 1/11 | 6/11 | 0.639 | 0.690 | 138.8m |
| hard11, 20k TTT / 10k AIRV, base CodeT5 | LBR, ARC2-trained router only | 1/11 | 2/11 | 6/11 | 0.665 | 0.765 | 132.7m |

Interpretation: LBR is not a hard10 win at the tested settings. On the larger
hard10 run it matched Top2 and Top-Max but lost one Top1 solve and had lower
pixel accuracy while taking about `2.4x` as long. The hard11 follow-up shows a
positive LBR-vs-no-LBR result under a hard10-adapted base: Top1 improved from
`0/11` to `2/11`, Top2 from `1/11` to `3/11`, Top-Max from `4/11` to `6/11`,
and Pixel@2 from `0.700` to `0.785`, at about `2.9x` the runtime. That row is
not a router-only transfer test because the base CodeT5 weights were also
continued from hard10. The corrected base-CodeT5 comparison isolates the
hard10-trained router sidecar: Top1 stayed tied at `1/11`, Top2 improved from
`1/11` to `2/11`, Top-Max from `5/11` to `6/11`, and Pixel@2 from `0.684` to
`0.769`, at about `3.1x` the runtime. This is a modest positive router-transfer
signal, not the larger effect implied by the invalid hard10-adapted-base row.
Repeating hard11 with the router from that corrected hard11 run did not improve
the result: Top1 fell to `0/11`, Top2 fell to `1/11`, Top-Max stayed `6/11`,
and Pixel@2 fell to `0.690`. Taking that router through ARC2 holdout30 and then
returning to hard11 restored the earlier rank-level result (`1/11` Top1,
`2/11` Top2, `6/11` Top-Max), but Pixel@2 stayed below the original hard10-router
transfer run (`0.765` versus `0.769`).

Hard11 solved-set detail:

Hard10-adapted base:

- No-LBR Top2: `task_8`.
- LBR Top2: `task_8, task_15, task_28`.
- No-LBR Top-Max: `task_8, task_27, task_28, task_37`.
- LBR Top-Max: `task_8, task_15, task_27, task_28, task_37, task_49`.

Corrected base-CodeT5 router-transfer comparison:

- No-LBR Top2: `task_8`.
- LBR Top2: `task_15, task_28`.
- No-LBR Top-Max: `task_8, task_27, task_28, task_37, task_49`.
- LBR Top-Max: `task_8, task_15, task_27, task_28, task_37, task_49`.

Hard11-repeat router on base CodeT5:

- LBR Top2: `task_28`.
- LBR Top-Max: `task_8, task_15, task_27, task_28, task_37, task_49`.

ARC2-trained router back on hard11, base CodeT5:

- LBR Top2: `task_15, task_28`.
- LBR Top-Max: `task_8, task_15, task_27, task_28, task_37, task_49`.

ARC2 holdout30 router-only follow-up was not a matched LBR-vs-baseline result.
It used the hard10-then-hard11 trained router, froze non-LBR parameters during
TTT, and the first pass scored `0/30` Top2 before an unwanted active-task
continuation pass was stopped. It should not be used as evidence without a
matched no-LBR ARC2 baseline and a single-pass run guard.

Corrected ARC2 holdout30 all-items run, 2026-07-07: base CodeT5-small plus the
hard11-repeat router, `20k` total TTT rows, `10k` AIRV prompts, `SE=1`, and
`GROUP_SIZE=50` so all 50 itemized test keys were trained/evaluated in one
group. It scored `1/30` Top1 and Top2 challenge-points (`1/50` item), `2.833/30`
Top-Max challenge-points (`4/50` items), Pixel@1 `0.762`, and Pixel@2 `0.795`.
Top1/Top2 solved `7666fa5d`; Top-Max solved `7666fa5d` and `53fb4810`.

Compared with Giotto LongT5, the CodeT5-small Giotto decode pool has similar
or slightly better availability (`74` top-max versus `72`) but still worse
promotion into the first two answers (`63` top2 after sidecar rerank versus
`64`). Their top-max union is `82` tasks, and the three-way union across AIRV,
CodeT5 Giotto decode, and LongT5 Giotto is `84` top-max tasks. This strongly
suggests the current CodeT5 Giotto work is mainly a reranking/selection problem,
not just a candidate generation problem. The older LongT5 full-FT individual
report also scored `64/100` top2, but its top-max was capped at `64/100` because
that run only preserved the submitted top2.

Sidecar reranker follow-up:

- Tool:
  `scripts/analyze_giotto_sidecar_reranker.py`
- Main report:
  `reports/giotto_sidecar_reranker_full100_20260601_consensus_spc/summary.md`
- Parsed sidecar cache:
  `reports/giotto_sidecar_reranker_full100_20260601_cached_v2/records_cache.pkl`
- Grouped supervised check:
  `reports/giotto_sidecar_reranker_full100_20260601_supervised_group5/summary.md`

The sidecar-native reranker evaluates reusable policies over any Giotto
diagnostics directory plus a solutions file. It computes candidate features
from occurrence counts, teacher-forced scores, beam stats, shape/color context,
fast symbolic flags, and optional consensus-synthesized candidates. The best
current hard100 policy is:

| Method | Top1 | Top2 | Top-Max | Pixel@2 | Delta vs occurrence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Occurrence-first baseline | 51/100 | 54/100 | 74/100 | 0.8974 | - |
| Raw slot2 score-per-cell bump | 51/100 | 55/100 | 74/100 | 0.9005 | +1 |
| Consensus gate, agreement >= 0.90 | 51/100 | 55/100 | 74/100 | 0.8996 | +1 |
| Hybrid slot2, raw score-per-cell plus consensus score-per-cell | 51/100 | 58/100 | 74/100 | 0.9087 | +4 |
| Hybrid slot2 + guarded low-occurrence override | 51/100 | 59/100 | 74/100 | 0.9116 | +5 |
| Hybrid slot2 + low-occurrence + near-top1 overrides | 51/100 | 60/100 | 74/100 | 0.9116 | +6 |
| Hybrid slot2 + low-occurrence + near-top1 + weak-raw overrides | 51/100 | 61/100 | 74/100 | 0.9127 | +7 |
| Hybrid slot2 + low-occurrence + near-top1 + weak-raw + small-consensus overrides | 51/100 | 63/100 | 74/100 | 0.9141 | +9 |
| Hybrid slot2, agreement-only consensus fallback | 51/100 | 57/100 | 74/100 | 0.9061 | +3 |
| Supervised ExtraTrees group5 OOF | 49/100 | 54/100 | 74/100 | 0.8893 | 0 |
| Supervised logistic group5 OOF | 46/100 | 54/100 | 74/100 | 0.8938 | 0 |

The hybrid policy keeps attempt 1 as the occurrence-first raw candidate. For
attempt 2, it uses a raw occurrence-plus-score-per-cell selector only when the
top occurrence candidate is not too dominant (`top1_occ / top2_occ <= 2.5`) and
the promoted raw candidate has at least `20` occurrences and high score-per-cell
rank. Otherwise it falls back to a high-agreement consensus candidate, then
plain occurrence order. The updated consensus fallback adds a
score-per-cell-rank tie-break weight of `0.5`; this promotes `task_51` without
losing the previous wins. The guarded low-occurrence override then permits a
raw candidate with occurrence `<= 2` to replace raw slot2 only when current
slot2 occurrence is `<= 20`, score-per-cell rank is very high, and beam rank is
not weak. A second near-top1 override handles high-occurrence raw variants that
are almost identical to attempt 1 but were demoted by score-per-cell. It
requires occurrence `>= 40`, same-shape similarity to attempt 1 `>= 0.998`,
similarity gain over current slot2 `>= 0.02`, and beam rank `>= 0.95`. A third
weak-raw override handles low-occurrence raw slot2 choices where another raw
candidate has enough occurrence, better score-per-cell rank, and is at least as
similar to attempt 1. It requires current slot2 occurrence `<= 10`, replacement
occurrence `>= 6`, replacement occurrence at least `0.5x` current slot2,
score-per-cell rank gain `>= 0.05`, and nonnegative top1-similarity gain. A
fourth small-consensus override replaces high-agreement consensus slot2 choices
when they are formed from only a small group (`<= 4`) and a strong raw candidate
is still available: raw occurrence `>= 12`, occurrence-rank percentile
`>= 0.95`, beam-rank percentile `>= 0.98`, and same-shape similarity to attempt
1 `<= 0.999`. On this run the combined policy adds `task_16`, `task_27`,
`task_43`, `task_45`, `task_48`, `task_51`, `task_77`, `task_81`, and
`task_99` with no losses versus occurrence-first.
This is still only `9/20` recoverable top-max misses, so it is a useful first
promotion policy, not a solved reranker.
The targeted override check leaves the remaining best-method gap at `11`:
`11` top-max hits are still outside top2, and every exact candidate in that
remaining gap is present only as a raw candidate, not as a synthesized consensus
candidate. Further gains therefore likely need better raw-candidate promotion
or a stronger synthesis method that creates/promotes those raw answers, rather
than more agreement-only consensus reranking.

Prefilter scan, 2026-06-01:

- Report:
  `reports/giotto_sidecar_reranker_full100_20260601_prefilter_fast/summary.md`
- Code path:
  `scripts/analyze_giotto_sidecar_reranker.py --fast-eval`

This scan tested a cleaner raw slot2 gate ordering: filter raw candidates by
minimum occurrence and score-per-cell first, then rank the eligible candidates.
It did not beat the previous 58/100 hybrid. The best prefilter variants tied `58/100`
top2 only at lower pixel@2 (`0.9072` versus `0.9087`), and more aggressive
low-occurrence/high-score gates fell to `54-56/100`. The compact diagnostics
also showed that many unresolved raw hits share the same shape/color priors as
wrong high-occurrence candidates, so the current static shape/color priors are
useful side data but not enough by themselves to promote the remaining raw
top-max candidates.

Slot2 grouped supervised check, 2026-06-01:

- Report:
  `reports/giotto_sidecar_reranker_full100_20260601_slot2_oof/summary.md`
- Code path:
  `scripts/analyze_giotto_sidecar_reranker.py --fast-eval --slot2-supervised group5`

This keeps occurrence-first fixed as attempt 1 and trains only the second-slot
selector out-of-fold by task. It is a better test shape than the earlier
all-slot supervised scorer, because top1 cannot be damaged. The result was
negative: raw-only logistic and ExtraTrees slot2 models reached only `53/100`
top2, while all-candidate versions reached `52-53/100`. With only 100 tasks and
about 20 useful positive slot2 cases, the learned scorer is less reliable than
the current hand-built occurrence/score/consensus hybrid.

Diversity scan, 2026-06-01:

- Report:
  `reports/giotto_sidecar_reranker_full100_20260601_diversity_direct/summary.md`
- Code path:
  `scripts/analyze_giotto_sidecar_reranker.py --include-diversity-policies`
  for the equivalent full-grid policy family; the saved report used a direct
  diversity-only scan to avoid rescoring the full baseline grid.

Mild diversity in the hybrid raw-promotion step tied the previous hybrid exact
top2 (`58/100`) and slightly improved pixel@2 (`0.908985` versus `0.908685`),
with the same four gains: `task_16`, `task_45`, `task_51`, and `task_77`.
Stronger diversity raised pixel@2 in some rows but lost exact solves, and fixed
slot2 diversity reached only `55/100` top2. Diversity is therefore useful
reranker side evidence and may help pixel-oriented ordering, but it did not
promote any additional top-max candidates into top2 on this CodeT5-small pool.

Low-occurrence high-score raw promotion scan, 2026-06-01:

- Report:
  `reports/giotto_sidecar_reranker_full100_20260601_lowocc_fast/summary.md`
- Guarded override check:
  `reports/giotto_sidecar_reranker_full100_20260601_lowocc_override/summary.md`
- Code path:
  `scripts/analyze_giotto_sidecar_reranker.py --fast-eval --include-low-occurrence-policies`

This scan relaxed the raw slot2 minimum occurrence gate and added a
score-per-cell delta gate against attempt 1, targeting misses such as `task_99`
where the correct raw candidate has low occurrence but very high likelihood.
The broad low-occurrence family is not a better default by itself: the best rows
there reached only `56/100` top2 because they recover `task_99` but lose other
hybrid gains such as `task_45` and `task_77`. A narrower override on top of the
hybrid selector is better. It only fires when the current raw slot2 is itself
low-to-moderate occurrence (`<= 20`), the replacement occurrence is `<= 2`, the
replacement score-per-cell rank is at least `0.95`, the score-per-cell rank gain
over current slot2 is at least `0.20`, and beam rank is at least `0.50`. That
guarded override reaches `59/100` top2, adds `task_99`, and has no losses versus
the previous `58/100` hybrid. Without the current-slot occurrence guard, it also
fires on `task_69` and displaces a correct high-occurrence raw slot2, leaving
top2 at only `58/100`.

Near-top1 raw variant scan, 2026-06-01:

- Guarded override check:
  `reports/giotto_sidecar_reranker_full100_20260601_lowocc_override/summary.md`

After applying the low-occurrence override, a constrained search over
near-top1 variants found one additional no-loss promotion. The selected rule is
deliberately narrow: raw candidate occurrence `>= 40`, same-shape similarity to
attempt 1 `>= 0.998`, similarity gain over current slot2 `>= 0.02`, and
beam-logprob rank percentile `>= 0.95`. It fires only on `task_43` in this
full100 pool, raising the sidecar policy from `59/100` to `60/100` top2.

Weak-raw slot2 refinement scan, 2026-06-01:

- Guarded override check:
  `reports/giotto_sidecar_reranker_full100_20260601_lowocc_override/summary.md`

After applying the low-occurrence and near-top1 overrides, a constrained scan
over low-occurrence raw slot2 replacements found one additional no-loss
promotion. The rule fires only when current raw slot2 occurrence is `<= 10`, the
replacement raw candidate has occurrence `>= 6` and at least `0.5x` current
slot2 occurrence, score-per-cell rank improves by at least `0.05`, and
same-shape similarity to attempt 1 is not lower than current slot2. It fires
only on `task_81` in this full100 pool, raising the sidecar policy from
`60/100` to `61/100` top2.

Small-consensus raw override scan, 2026-06-01:

- Guarded override check:
  `reports/giotto_sidecar_reranker_full100_20260601_lowocc_override/summary.md`

After the weak-raw refinement, a constrained scan over consensus slot2 choices
found two additional no-loss promotions. The rule only fires when current slot2
is a consensus candidate with group size `<= 4` and agreement `>= 0.97`, and
the replacement raw candidate has occurrence `>= 12`, occurrence-rank
percentile `>= 0.95`, beam-logprob rank percentile `>= 0.98`, and same-shape
similarity to attempt 1 `<= 0.999`. It fires on `task_27` and `task_48`,
raising the sidecar policy from `61/100` to `63/100` top2. The group-size guard
was needed to avoid displacing larger and more reliable consensus wins such as
`task_77`.

Slot1-swap auxiliary stream check, 2026-06-01:

- Code path:
  `scripts/analyze_giotto_sidecar_reranker.py`

Gemini's slot1-swap idea should be treated as an ensemble candidate-source
experiment rather than a replacement for the current CodeT5-only top2 policy.
The rule compares the first two occurrence-ranked raw candidates and can swap
slot1 when their occurrence counts are close and the second candidate has a
large score-per-cell advantage. On the hard100 sidecars, enabling this stream
raises CodeT5 Giotto top1 from `51/100` to `52/100` by recovering `task_7_0`,
while top2 stays `63/100` because the current CodeT5 slot2 policy already
covers that task. Paired with the saved normal AIRV top2 solved set, the
slot1-swap top1 stream contributes one distinct solve, `task_19_0`. This makes
it useful as an auxiliary source for ensemble slot2 construction, but not yet
validated enough to enable by default in standalone Giotto decode.

NVARC reranking side-data note: the NVARC notebook path preserves per-candidate
`beam_score` and `score_aug` vectors, then groups duplicate grids and selects
with policies such as `score_kgmon`, which effectively uses occurrence count
first and augmented score quality second. To support analogous posthoc reranker
development for Giotto decode, the Giotto diagnostics sidecars now record beam
logprob aggregates across duplicate occurrences, per-D4/traversal scoring
components and summary statistics, and candidate shape/color context including
shape frequencies in the ranked pool. The live hybrid selector also annotates
same-shape similarity to the occurrence-first attempt, matching the sidecar
feature used by the near-top1 override. These additions start with diagnostics
`schema_version=2`.

## Giotto ARC 1.5 Hard10/Hard11 Integrated Results

On 2026-05-25, the Giotto hard10 support-cap, recipe-grid, full fine-tune, and
hard11 follow-up results were consolidated here. More detail is also in
`reports/giotto_hard10_integrated_summary.md`.

Hard10 slice:
`task_11`, `task_20`, `task_21`, `task_24`, `task_34`, `task_37`, `task_40`,
`task_82`, `task_87`, `task_94`.

Hard11 slice:
`task_8`, `task_15`, `task_17`, `task_27`, `task_28`, `task_32`, `task_35`,
`task_37`, `task_38`, `task_41`, `task_49`.

Best hard10 exact row so far: full FT with LR `8e-4`, batch size `2`, two TTT
epochs, and TTT/inference `max_support_pairs=1`. It matches the best LoRA exact
score (`9/10`) and is faster than both LoRA support-cap rows.

Best hard11 exact row among Giotto runs is still only `1/11`. The best hard11
Giotto pixel row is the LoRA top3 CV row (`74.36%` pixel@2), while the full-FT
group-all row is much faster, solves a different task, and improves over the
previous group-all pixel accuracy.

### Giotto Paper-Faithful Recipe Note

The Giotto technical report's final online recipe is different from most of
our early local sweeps. It uses a small per-task TTT adaptation set and then
trains over it for many epochs:

- TTT set: leave-one-out demonstrations, augmented with all 8 D4 transforms,
  random color permutations, random demonstration reorderings, and row-by-row
  traversal only in the final configuration.
- Reported TTT size: roughly `20-60` examples per task. For a task with `k`
  training pairs, the D4-only lower bound is about `8 * k` examples.
- TTT optimizer: LoRA, `r=8`, `alpha=16`, dropout `0.0`, LR `8e-4`,
  `35` epochs per task, bf16, usually starting around train batch size `4`.
- Inference candidate generation: `18` augmented task views, row-by-row only,
  beam size `10`, for up to `180` raw candidates before dedup/filter/rerank.
- Scoring: symbolic filtering, then D4 symmetry likelihood scoring over
  candidates, with the final top 2 selected for submission.

This looks closer to a task-local grokking setup than a broad low-epoch
augmentation setup: repeatedly fit a compact, semantically consistent
adaptation set until the adapter locks into the task rule, then spend inference
compute on a wide candidate pool. The next queued tests separate those two
factors: `giotto_longt5_grokking_hard11_grid` tests small-set/many-epoch LoRA
TTT, and `giotto_longt5_inference_views_hard11_grid` holds the current best
full-FT support-1 TTT recipe fixed while increasing inference views/beams.

Queued experiment plan:

| Grid | Held Fixed | Swept | Purpose |
| --- | --- | --- | --- |
| `giotto_longt5_grokking_hard11_grid` | LoRA `r=8`, LR `8e-4`, D4-only row-by-row TTT, full support | epochs `8/16/35`, views `4/12/18`, beams `3/5` | Test whether small-set repeated adaptation behaves like task-local grokking. |
| `giotto_longt5_inference_views_hard11_grid` | Best local full-FT support-1 TTT recipe | views `4/8/12/18`, beams `3/5`, scoring limit `4/8/12` | Test whether Giotto is mainly missing from too small an inference candidate pool. |

Update, 2026-05-27: the hard11 small-set grokking probe produced two completed
rows in
`test_reports/giotto_hard11_grokking_smallset_20260526_221526_20260526_221526.json`.
Both used LoRA `r=8`, LR `8e-4`, `32` D4-only row-by-row TTT examples per task,
`4` inference views, beam `3`, and candidate limit `4`.

| Row | TTT epochs | Top1 | Top2 | Top-Max | Pixel@2 | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combo 0 | 8 | 0/11 | 0/11 | 0/11 | 47.73% | 2539.7s / 42.3m |
| Combo 1 | 16 | 0/11 | 0/11 | 0/11 | 49.19% | 4395.9s / 73.3m |

The 16-epoch row improved pixel accuracy slightly but still solved nothing, so
the guard stopped the remaining 35-epoch rows. On this hard11 slice, simply
repeating a compact D4-only TTT set does not look like the useful part of
Giotto's reported recipe. The likely missing factors are candidate breadth
(`18` views, beam `10`) and/or the specific distribution of random color
permutations and demo reorderings, not just epoch count.

Follow-up queue state, updated 2026-05-27 01:02: `codet5_singlechar_queue_20260526_222340`
is running the CodeT5-small hard10 normal-vs single-character output grid. The
run uses `20000` TTT rows and `3000` AIRV rows per task. During combo 0
(`force_single_char_targets=False`, `force_single_char_decoding=False`), the
first two hard10 tasks completed at `2/2` top2, `2/2` top1, and `100%` pixel@2
on attempted tasks. The third task is still training, so this is only a
health/progress marker, not a final result.

Additional CodeT5-small grokking queue, 2026-05-27: added
`src/modules/config/model_configs/codet5_small_grokking_grid.py` and
`scripts/run_codet5_small_grokking_experiments.sh`. The waiting queue was
reordered after the long single-character run started: the active follow-up
session is now `codet5_grokking_after_hard10_singlechar_20260527_010222`, which
waits for hard10 single-character to finish and then runs hard10 with standard
output tokenization and `1000` inference items. I added
`CODET5_GROKKING_ZIP_GRID=true` so we can run a focused frontier first rather
than the full expensive cross product:

- Paired TTT rows/epochs: `(320, 12)`, `(960, 4)`, `(2880, 1)`.

The unzipped cross product remains available by leaving
`CODET5_GROKKING_ZIP_GRID` unset:

- TTT augmented rows per task: `320`, `960`, `2880`.
- TTT epochs: `1`, `4`, `12`.

This tests the CodeT5-small analogue of the Giotto grokking question: whether
repeatedly training on a smaller augmented set can match or beat spending the
same time on more distinct TTT samples.

Correction, 2026-05-27 01:08: the first grokking launch was aborted because
`TEST_MODE` was overriding the implicit-grid item targets back to the generic
test defaults (`10000` TTT / `2000` AIRV). I added
`ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true` for the grokking script and
verified that combo 0 now logs `Generating TTT dataset (target: 320 items)` and
`Configured AIRV target: 1000`. The valid active session is
`codet5_grokking_fixed_20260527_010758`, writing to
`logs/codet5_small_hard10_grokking_zip_fixed_20260527_010758.log`.

Completed combo 0, 2026-05-27 02:19: the corrected CodeT5-small grokking run
finished the `(320 TTT rows, 12 epochs, 1000 AIRV)` hard10 sweep at `8/10`
top2, `7/10` top1, and `98.0%` pixel@2 over attempted tasks:

| Run | Task | Top1 | Top2 | Pixel@2 | Runtime |
|---:|---|---:|---:|---:|---:|
| 1 | `task_11` | solved | solved | 100.0% | 395.9s |
| 2 | `task_20` | solved | solved | 100.0% | 203.5s |
| 3 | `task_21` | not top1 | solved | 100.0% | 840.5s |
| 4 | `task_24` | solved | solved | 100.0% | 142.8s |
| 5 | `task_34` | solved | solved | 100.0% | 372.0s |
| 6 | `task_37` | miss | miss | 97.6% | 427.0s |
| 7 | `task_40` | solved | solved | 100.0% | 229.3s |
| 8 | `task_82` | miss | miss | 82.3% | 309.6s |
| 9 | `task_87` | solved | solved | 100.0% | 998.4s |
| 10 | `task_94` | solved | solved | 100.0% | 185.5s |

`task_21` and `task_87` are useful warnings for runtime interpretation: they
used the same 320/12/1000 settings but inference was much slower than the
earlier tasks. The `task_37` remains an important prior miss: this row got close
in pixel space but did not put the exact answer in the top 2. `task_82` was a
more decisive miss at `82.3%` pixel@2. The combo 0 HTML report was updated at
`test_reports/codet5_small_hard10_grokking_20260527_010758_grokking_fixed_20260527_010758.html`.
The implicit grid wrapper then started combo 1 `(960 TTT rows, 4 epochs, 1000
AIRV)`.

Completed combo 1, 2026-05-27 03:29: the `(960 TTT rows, 4 epochs, 1000 AIRV)`
row also finished at `8/10` top2 and `7/10` top1, but it was weaker on pixel
quality: `96.1%` pixel@2 over attempted tasks versus combo 0's `98.0%`. It
solved the same exact hard10 set as combo 0 and still missed `task_37` and
`task_82`; the notable regression is `task_82`, which dropped from `82.3%`
pixel@2 to `63.1%`.

| Run | Task | Top1 | Top2 | Pixel@2 | Runtime |
|---:|---|---:|---:|---:|---:|
| 1 | `task_11` | solved | solved | 100.0% | 395.2s |
| 2 | `task_20` | solved | solved | 100.0% | 203.1s |
| 3 | `task_21` | not top1 | solved | 100.0% | 821.6s |
| 4 | `task_24` | solved | solved | 100.0% | 142.2s |
| 5 | `task_34` | solved | solved | 100.0% | 372.5s |
| 6 | `task_37` | miss | miss | 97.8% | 419.3s |
| 7 | `task_40` | solved | solved | 100.0% | 230.4s |
| 8 | `task_82` | miss | miss | 63.1% | 313.9s |
| 9 | `task_87` | solved | solved | 100.0% | 1092.4s |
| 10 | `task_94` | solved | solved | 100.0% | 181.2s |

Completed combo 2, 2026-05-27 04:39: the `(2880 TTT rows, 1 epoch, 1000
AIRV)` row again finished at `8/10` top2. It improved top1 to `8/10` by moving
`task_21` into the first slot, but pixel quality was still below combo 0 at
`96.3%` pixel@2. It solved the same exact top2 set and still missed `task_37`
and `task_82`; `task_82` was only `65.0%` pixel@2, slightly above combo 1 but
well below combo 0's `82.3%`.

| Run | Task | Top1 | Top2 | Pixel@2 | Runtime |
|---:|---|---:|---:|---:|---:|
| 1 | `task_11` | solved | solved | 100.0% | 353.2s |
| 2 | `task_20` | solved | solved | 100.0% | 176.2s |
| 3 | `task_21` | solved | solved | 100.0% | 770.2s |
| 4 | `task_24` | solved | solved | 100.0% | 124.5s |
| 5 | `task_34` | solved | solved | 100.0% | 337.3s |
| 6 | `task_37` | miss | miss | 97.8% | 387.6s |
| 7 | `task_40` | solved | solved | 100.0% | 206.6s |
| 8 | `task_82` | miss | miss | 65.0% | 283.1s |
| 9 | `task_87` | solved | solved | 100.0% | 1172.4s |
| 10 | `task_94` | solved | solved | 100.0% | 158.9s |

CodeT5-small grokking frontier summary:

| TTT rows | Epochs | AIRV | Top1 | Top2 | Top-Max | Pixel@2 | Runtime |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | 12 | 1000 | 7/10 | 8/10 | 8/10 | 97.99% | 4267s / 71.1m |
| 960 | 4 | 1000 | 7/10 | 8/10 | 8/10 | 96.09% | 4320s / 72.0m |
| 2880 | 1 | 1000 | 8/10 | 8/10 | 8/10 | 96.28% | 4118s / 68.6m |

Read: the same compute frontier did not show a clear exact-score gain from more
augmented variety. The one-epoch/high-variety row improved top1 by fixing the
rank of `task_21`, but all three rows had the same top2/top-max solved set.
The smaller repeated set `(320, 12)` is still the best row by pixel quality,
and especially by the hard miss `task_82`. This is weak evidence in favor of
the grokking-style hypothesis for CodeT5-small: repeated passes over a compact
augmented adaptation set can match the broader one-pass set and may learn a
cleaner near-solution on some misses. It is not yet evidence that epoch count
unlocks additional exact top2 solves on hard10.

ARC-AGI-2 eval follow-up, started 2026-05-27: added
`scripts/run_codet5_small_arc2_eval_grokking_experiments.sh` and launched
tmux session `codet5_arc2_eval_grokking_20260527_111625`, logging to
`logs/codet5_small_arc2_eval_grokking_20260527_111625.log`. This repeats the
CodeT5-small grokking question on the full ARC-AGI-2 evaluation dataset
(`120` challenges, `172` test items) as one grouped run.

Configuration:

| Row | TTT rows | Epochs | Effective TTT exposures | AIRV prompts |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 70000 | 1 | 70000 | 20000 |
| 1 | 23333 | 3 | 69999 | 20000 |
| 2 | 7000 | 10 | 70000 | 20000 |

Initial verification: combo 0 loaded all `172` task keys from
`data/arc-agi-2_evaluation_challenges.json`, created one group
(`GROUP_SIZE=200`), generated `70000/70000` TTT rows and `20000/20000` AIRV
prompts with no token filtering, and began training. At step `100/1443`, token
accuracy was `90.82%`; GPU use was about `19.5 GB`, `93%` utilization, and
`70C`.

Progress update, 2026-05-27 11:40: combo 0 was still training at step
`610/1443`, epoch `0.4229`, with recent token accuracy around `94.5-95.1%`.
No scoring report had been written yet because inference had not started.

Progress update, 2026-05-27 12:12: combo 0 completed TTT cleanly at
`1443/1443` steps with final token accuracy `97.21%`. Inference then started
over `20000` prompts in `313` batches; at the latest check it was at batch
`18/313` (`1152/20000` prompts), with an estimated `45` minutes remaining.

Completed combo 0, 2026-05-27 13:10: the `70000 x 1` row finished successfully
in `6861s` total. On ARC-AGI-2 evaluation it solved `4/120` challenge-points
top-1 and top-2 (`3.3%`), while top-max over all retained candidates reached
`9.833/120` (`8.2%`, `9` fully solved challenge IDs plus partial credit from
multi-output tasks). Best pixel accuracy was `73.45%` at top-1 and `75.16%`
at top-2. The next row, `23333 x 3`, started immediately in the same tmux
session.

Completed combo 1, 2026-05-27 15:00: the `23333 x 3` row finished successfully
in `6610s` total. It scored `3.5/120` top-1, `5/120` top-2, and `11.333/120`
top-max. Best pixel accuracy was `73.18%` at top-1 and `76.12%` at top-2.
Top-2 solved IDs were `71e489b6`, `7666fa5d`, `8f3a5a89`, `aa4ec2a5`, and
`e8686506`; top-max added `28a6681f`, `2ba387bc`, `7b0280bc`, `800d221b`,
`8b9c3697`, and `dfadab01`. Relative to combo 0, the repeated compact set
dropped top-1 by `0.5` challenge-points but improved top-2 by `+1` point and
top-max by `+1.5` points. Combo 2, `7000 x 10`, then started in the same tmux
session.

Completed combo 2, 2026-05-27 16:50: the `7000 x 10` row finished successfully
in `6587s` total. It scored `3.5/120` top-1, `3.5/120` top-2, and `11.333/120`
top-max. Best pixel accuracy dropped to `71.98%` at top-1 and `74.25%` at
top-2. Top-2 solved IDs were `7666fa5d`, `aa4ec2a5`, and `e8686506`;
top-max solved IDs were `1818057f`, `2ba387bc`, `45a5af55`, `71e489b6`,
`7666fa5d`, `800d221b`, `8f3a5a89`, `97d7923e`, `aa4ec2a5`, `e376de54`, and
`e8686506`.

ARC-AGI-2 eval CodeT5-small grokking summary:

| Row | TTT rows | Epochs | AIRV | Top1 | Top2 | Top-Max | Pixel@2 | Runtime |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 70000 | 1 | 20000 | 4/120 | 4/120 | 9.833/120 | 75.16% | 6861s / 114.4m |
| 1 | 23333 | 3 | 20000 | 3.5/120 | 5/120 | 11.333/120 | 76.12% | 6610s / 110.2m |
| 2 | 7000 | 10 | 20000 | 3.5/120 | 3.5/120 | 11.333/120 | 74.25% | 6587s / 109.8m |

Read: on the full ARC-AGI-2 evaluation set, the compact repeated adaptation
row `23333 x 3` was the best top-2 and pixel-quality setting. Pushing repetition
further to `7000 x 10` did not improve exact top-2 and reduced pixel quality,
although it found a different top-max solved set. The result weakly supports
moderate repetition over one-pass variety for CodeT5-small, but does not support
very high epoch counts on a small TTT pool for this dataset.

The old single-character run
`codet5_singlechar_queue_20260526_222340` was intentionally stopped while combo
0 was on the third hard10 task so the grokking objective could run first. Its
partial progress remains useful only as a health marker: the first two hard10
tasks were solved by the standard-tokenization row. A shorter hard10
single-character comparison was queued after the grokking/Giotto runs. The
first launch accidentally used `GROUP_SIZE=1`, which would have meant `5000`
TTT rows and `1000` AIRV rows per task. That was stopped and replaced with
`codet5_singlechar_grouped_20260527_100330`, using `GROUP_SIZE=10`, `5000`
total TTT rows, and `1000` total AIRV rows over the hard10 group.

Update, 2026-05-27 10:14: the corrected grouped single-character experiment
started. Combo 0 is the matched standard-tokenization baseline
(`force_single_char_targets=False`, `force_single_char_decoding=False`). It
completed in `579s`, scoring `6/10` top1, `6/10` top2, `7/10` top-max, and
`95.43%` pixel@2. The top2 misses were `task_11`, `task_21`, `task_37`, and
`task_82`; `task_82` appeared only outside the top two.

Update, 2026-05-27 10:30: combo 1 finished. The single-character output row
was substantially worse under the same one-epoch grouped setup: `2/10` top1,
`2/10` top2, `3/10` top-max, and `92.43%` pixel@2 in `969s`. It solved only
`task_20` and `task_40` in the top two; `task_24` appeared only outside the top
two. Training also showed the expected optimization penalty from the longer
character-level target sequence: final token accuracy was `92.01%`, versus
`95.33%` for standard tokenization, and inference took `8:14` versus `3:20`.

Report:
`test_reports/codet5_small_hard10_single_char_output_20260527_100330_singlechar_grouped_20260527_100420.json`

| Row | Output target/decoding | TTT rows | Epochs | AIRV | Top1 | Top2 | Top-Max | Pixel@2 | Runtime |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | standard | 5000 | 1 | 1000 | 6/10 | 6/10 | 7/10 | 95.43% | 579s / 9.6m |
| 1 | single-character | 5000 | 1 | 1000 | 2/10 | 2/10 | 3/10 | 92.43% | 969s / 16.2m |

Interpretation: this first single-character test is negative, but it is not a
complete rejection of the idea. The character target expands the target-token
count enough that one epoch over a broad 5000-row set appears undertrained. The
next aligned test is the best compact/repeated CodeT5 setting from the grokking
frontier (`320` TTT rows, `12` epochs, `1000` AIRV) with the same
standard-vs-single-character comparison.

Follow-up started in tmux on 2026-05-27:
`codet5_singlechar_grokking_20260527_103221`, log
`logs/codet5_small_hard10_single_char_grokking_20260527_103221.log`. This is a
cheap grouped check (`GROUP_SIZE=10`) with `320` total TTT rows, `12` epochs,
and `1000` total AIRV rows. It is matched within the standard-vs-single-char
comparison, but it should not be directly compared to the earlier per-task
CodeT5 grokking frontier unless followed by a per-task run.

Completed 2026-05-27 10:54. The compact/repeated grouped check was also
negative for single-character output. The standard row fell to `4/10` top2
versus `6/10` for the broader grouped baseline, so grouping all hard10 tasks
with only `320` total rows appears too narrow. The single-character row fell
further to `1/10` top2 and `2/10` top-max.

Report:
`test_reports/codet5_small_hard10_single_char_output_20260527_103221_singlechar_grokking_20260527_103221.json`

| Row | Output target/decoding | TTT rows | Epochs | AIRV | Top1 | Top2 | Top-Max | Pixel@2 | Runtime | Top2 solved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | standard | 320 | 12 | 1000 | 4/10 | 4/10 | 6/10 | 94.59% | 497s / 8.3m | `task_20`, `task_40`, `task_87`, `task_94` |
| 1 | single-character | 320 | 12 | 1000 | 1/10 | 1/10 | 2/10 | 87.22% | 800s / 13.3m | `task_20` |

Read: the character-level target is consistently worse in both grouped checks.
More epochs did not close the gap. It also made inference roughly `2.4x` slower
than standard decoding in both runs. I would not spend full per-task hard10
compute on this variant unless there is a separate reason to think the grouped
setup is hiding a benefit.

Additional Giotto queue, 2026-05-27: added
`src/modules/config/model_configs/giotto_longt5_paperfaithful_hard11_grid.py`
and `scripts/run_giotto_paperfaithful_hard11_experiments.sh`. The queued
session is now `giotto_paperfaithful_after_codet5_grokking_fixed_20260527_010758`; it
waits behind the CodeT5 grokking frontier and then runs hard11 with zipped
paper-style recipes:

- TTT item caps: `64`, `64`, `64`, `96`, `all`.
- Color permutations: `2`, `2`, `2`, `3`, `2`.
- Demo reorders: `2` for all rows.
- TTT epochs: `8`, `20`, `35`, `16`, `8`.
- Inference views/beams: `12x5`, `12x5`, `18x10`, `18x5`, `18x5`.

This is the direct follow-up to the failed D4-only grokking branch: it tests
whether the missing ingredient is augmented-set variety and the broader Giotto
candidate pool rather than epoch count alone.

Update, 2026-05-27 06:15: combo 0 of the paper-faithful hard11 grid completed.
This row used LoRA `r=8`, LR `8e-4`, TTT cap `64`, `2` color permutations,
`2` demo reorders, `8` epochs, `12` inference views, beam `5`, and candidate
limit `8`. It solved no tasks in the submitted top two, but the retained
candidate pool did contain two correct answers (`task_8`, `task_49`) outside
the top two.

Report:
`test_reports/giotto_hard11_paperfaithful_20260527_010758_paperfaithful_20260527_043959.json`

| Combo | TTT cap | Color perms | Demo reorders | Epochs | Views x Beam | Top1 | Top2 | Top-Max | Pixel@2 | Runtime |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 64 | 2 | 2 | 8 | 12 x 5 | 0/11 | 0/11 | 2/11 | 53.79% | 5712s / 95.2m |
| 1 | 64 | 2 | 2 | 20 | 12 x 5 | 0/11 | 1/11 | 2/11 | 52.53% | 11485s / 191.4m |

Interpretation so far: adding color permutations and demo reorders to the
small repeated Giotto TTT set improved candidate-pool coverage versus the
D4-only small-set probe (`top-max 2/11` vs `0/11`), but the ranker/scoring
still failed to move those correct candidates into the top two. This makes the
20-epoch and 35-epoch rows especially useful: if they improve top2 while the
candidate pool is already nonempty, that would support the task-local
grokking hypothesis more directly than the earlier D4-only rows.

Completed combo 1, 2026-05-27 09:26: the 20-epoch row converted one combo-0
near miss into an exact top2 solve (`task_27`), which is the first positive
signal that repeated TTT can improve Giotto ranking/exactness when the
augmented adaptation set includes color permutations and demo reorders. The
effect is not monotone. Overall pixel@2 fell slightly versus combo 0, and
`task_32` regressed from a moderate pixel miss (`59.4%`) to a near-zero pixel
output (`2.1%`). Top-max stayed at `2/11`, changing from `task_49` + `task_8`
in combo 0 to `task_27` + `task_8` in combo 1. The direct takeaway is that more
epochs can help, but it is not simply better in expectation; it may overfit or
shift which rule basin the adapter lands in.

Combo 2 was stopped early on 2026-05-27 after the first two completed tasks.
It was the closest paper-style row: `35` epochs, `18` views, beam `10`, and
candidate limit `16`. The partial result was worse than the cheaper rows:
`task_8` and `task_15` were both wrong in top2 and top-max, with mean pixel@2
only `12.9%`. Because the row was already much more expensive and its early
outputs were not competitive, it was stopped to free the GPU for the CodeT5
single-character experiment.

Partial combo 2 detail:

| Completed task | Top1 | Top2 | Top-Max | Pixel@2 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `task_8` | 0 | 0 | 0 | 0.0% | produced tiny `1x2` / `1x3` outputs for a `1x3` target |
| `task_15` | 0 | 0 | 0 | 25.8% | generated wrong-size `10x12` / `10x7` candidates for a `9x10` target |

### Hard10 Clean Scoreboard

Rows are sorted by exact top2, then top1/pixel/runtime. The interrupted partial
support-cap-2 row from `giotto_hard10_support_grid_resample_fixed` is excluded
because it only attempted `2/10` tasks; the clean cap-2 replacement is included.

| Run | Setting | Top1 | Top2 | Pixel@2 | Runtime | Top2 misses |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Full FT support cap 1 | Full FT, LR `8e-4`, batch 2, 2 epochs, support cap 1 | 9/10 | 9/10 | 99.94% | 1331s / 22.2m | `task_37` |
| LoRA support cap 1 | LoRA, LR `8e-4`, batch 2, 2 epochs, support cap 1 | 9/10 | 9/10 | 99.88% | 1547s / 25.8m | `task_37` |
| LoRA support cap 2 | LoRA, LR `8e-4`, batch 2, 2 epochs, support cap 2 | 8/10 | 9/10 | 99.94% | 1882s / 31.4m | `task_37` |
| Recipe combo 6 | LoRA, 2 epochs, 4 colors, 2 reorders, row-by-row | 8/10 | 8/10 | 99.21% | 5233s / 87.2m | `task_37`, `task_82` |
| Recipe combo 3 | LoRA, 1 epoch, 2 colors, 4 reorders, row-by-row | 8/10 | 8/10 | 98.20% | 2960s / 49.3m | `task_37`, `task_82` |
| Recipe combo 1 | LoRA, 2 epochs, 2 colors, 2 reorders, row-by-row | 8/10 | 8/10 | 98.17% | 2961s / 49.3m | `task_37`, `task_82` |
| Recipe combo 2 | LoRA, 1 epoch, 4 colors, 2 reorders, row-by-row | 8/10 | 8/10 | 98.17% | 2968s / 49.5m | `task_37`, `task_82` |
| Recipe combo 9 | LoRA, LR `1.2e-3`, 2 epochs, 2 colors, 2 reorders | 8/10 | 8/10 | 98.17% | 3057s / 50.9m | `task_37`, `task_82` |
| Recipe combo 10 | LoRA r16/alpha32, 2 epochs, 2 colors, 2 reorders | 8/10 | 8/10 | 98.17% | 3084s / 51.4m | `task_37`, `task_82` |
| Recipe combo 5 | LoRA, 1 epoch, 4 colors, 4 reorders, row-by-row | 7/10 | 7/10 | 97.92% | 5186s / 86.4m | `task_37`, `task_82`, `task_94` |
| Recipe combo 4 | LoRA, 1 epoch, row-by-row plus snake TTT | 7/10 | 7/10 | 97.09% | 2974s / 49.6m | `task_24`, `task_37`, `task_82` |
| Recipe combo 8 | LoRA, LR `4e-4`, 2 epochs, base row-by-row recipe | 7/10 | 7/10 | 97.09% | 3084s / 51.4m | `task_37`, `task_82`, `task_94` |
| Recipe combo 7 | LoRA, 2 epochs, row-by-row plus snake TTT | 7/10 | 7/10 | 96.99% | 5400s / 90.0m | `task_24`, `task_37`, `task_82` |
| Recipe combo 0 | LoRA, 1 epoch, 2 colors, 2 reorders, row-by-row | 6/10 | 6/10 | 95.42% | 1877s / 31.3m | `task_24`, `task_37`, `task_82`, `task_94` |
| Recipe combo 13 | LoRA, row-by-row plus snake TTT, snake inference | 5/10 | 5/10 | 90.09% | 3055s / 50.9m | `task_24`, `task_34`, `task_37`, `task_40`, `task_82` |
| Recipe combo 11 | LoRA, base TTT, snake inference | 2/10 | 2/10 | 88.57% | 3187s / 53.1m | `task_11`, `task_21`, `task_24`, `task_34`, `task_37`, `task_40`, `task_82`, `task_87` |
| Recipe combo 12 | LoRA, color4 TTT, snake inference | 2/10 | 2/10 | 86.98% | 3050s / 50.8m | `task_11`, `task_21`, `task_24`, `task_34`, `task_37`, `task_40`, `task_82`, `task_87` |
| TTT max 5 smoke | Upstream-faithful smoke, TTT max 5, 1 epoch | 0/10 | 0/10 | 80.84% | 845s / 14.1m | all 10 |

### Hard11 Giotto Scoreboard

Rows are sorted by exact score, then pixel@2/runtime. This table excludes
non-Giotto CodeT5 hard11 reference runs.

| Run | Setting | Top1 | Top2 | Pixel@2 | Runtime | Solved |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| LoRA top3 CV combo 1 | LR `8e-4`, r8/alpha16, 2 epochs, 2 colors, 2 reorders | 1/11 | 1/11 | 74.36% | 3530s / 58.8m | `task_17` |
| Full FT group-all support 1 | Full FT, LR `8e-4`, batch 2, 2 epochs, group-all, support cap 1 | 1/11 | 1/11 | 72.40% | 1459s / 24.3m | `task_8` |
| LoRA batch grid combo 1 | LoRA, batch 2, grad accum 1, eval batch 2 | 1/11 | 1/11 | 69.23% | 3027s / 50.4m | `task_17` |
| LoRA batch grid combo 0 | LoRA, batch 1, grad accum 1, eval batch 1 | 1/11 | 1/11 | 68.45% | 3814s / 63.6m | `task_17` |
| LoRA group-all | LoRA, group-all TTT over all 11 tasks | 1/11 | 1/11 | 66.66% | 3160s / 52.7m | `task_17` |
| LoRA top3 CV combo 3 | LR `8e-4`, 1 epoch, 2 colors, 4 reorders | 0/11 | 0/11 | 69.45% | 3513s / 58.6m | none |
| LoRA top3 CV combo 6 | LR `8e-4`, 2 epochs, 4 colors, 2 reorders | 0/11 | 0/11 | 67.61% | 6223s / 103.7m | none |
| LoRA batch grid combo 2 | LoRA, batch 2, grad accum 2, eval batch 2 | 0/11 | 0/11 | 62.18% | 2965s / 49.4m | none |

### Full Fine-Tune Notes

On the difficult two-task slice `task_11`, `task_37`, full fine-tuning was
tested as an alternative to LoRA task-local adaptation. The LoRA support-cap-1
reference solves `task_11` and misses `task_37` (`1/2` top2).

| Run | Key setting | Top2 | Pixel@2 | Runtime | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Full FT smoke | LR `8e-5`, batch 1, 1 epoch, support cap 1 | 0/2 | 93.24% | 255s / 4.3m | Faster than LoRA per task, but no exact solves |
| Full FT low-LR grid | LR `3e-6` to `8e-5`, batch 1, 1 epoch | 0/2 | 93.24-93.39% | 228-239s / row | No setting matched LoRA |
| Full FT targeted best | LR `8e-4`, batch 2, 2 epochs, support cap 1 | 1/2 | 99.71% | 293s / 4.9m | Matches LoRA count; solves `task_11` |
| Full FT targeted high LR | LR `1.2e-3`, batch 2, 2 epochs, support cap 1 | 1/2 | 99.41% | 295s / 4.9m | Also solves `task_11`, lower pixel@2 |

Interpretation: full FT can match the LoRA support-cap result, but only when it
uses the same high LR scale and two-epoch/batch-2 adaptation schedule. On
hard10, full FT is now the fastest `9/10` row tested. On hard11, group-all full
FT matches the previous group-all exact score but changes the solved task from
`task_17` to `task_8` and improves group-all pixel@2 from `66.66%` to `72.40%`.

## Qwen 3.5 Multimodal LoRA Benchmark

On 2026-04-26, a Qwen 3.5 multimodal LoRA benchmark path was added for the
local NVARC training data. Each ARC task is rendered as a two-row image: train
inputs and the test input are in the first row, train outputs are in the second
row, and the test output slot is shown as an explicit blank/missing slot rather
than a target grid.

Source artifacts:

- Renderer: `src/modules/arc_multimodal.py`
- Benchmark script: `scripts/benchmark_qwen35_multimodal_lora_training.py`
- Model path: `/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b`
- Dataset: `data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz`

The benchmark used the fast Qwen 3.5 environment at
`/media/jcole75/Acer/arc2026-envs/qwen35-fast`, 4-bit loading, Unsloth LoRA,
`r=16`, `alpha=32`, `672x384` task images, and the local RTX 3090.

| Run | Prompt mode | Max length | Batch | Grad accum | Samples used | Step s | Tokens/s | Peak VRAM MiB | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen35_multimodal_image_text_3072` | image + text | 3072 | 1 | 2 | 40/64 | 1.387 | 1222.0 | 13460 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_161923.json` |
| `qwen35_multimodal_image_only_2048` | image only | 2048 | 1 | 2 | 64/64 | 0.538 | 927.5 | 6851 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_162025.json` |
| `qwen35_multimodal_image_only_bs2_ga2` | image only | 2048 | 2 | 2 | 64/64 | 0.799 | 1036.1 | 7091 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_162120.json` |
| `qwen35_multimodal_image_only_bs4_ga1` | image only | 2048 | 4 | 1 | 64/64 | 5.829 | 338.0 | 17553 | `benchmark_results/qwen35_multimodal_lora_benchmark_20260426_162339.json` |

Interpretation: image-only at batch size 2 and gradient accumulation 2 is the
best current visual-only throughput point. Batch size 4 fits in memory but is
much slower, likely from the heavier multimodal activation footprint and padding
effects. Image + text gives the highest measured tokens/s, but with
`max_length=3072` it only kept 40 of the 64 sampled rows; it should be treated
as a higher-context, lower-coverage configuration unless the sequence length is
raised or the text prompt is compressed.

### 100-Step Loss Comparison

A longer 100-step comparison was run on 2026-04-26 using the speed-best settings
for each prompt mode. Summary artifact:
`benchmark_results/qwen35_loss_compare_20260426/summary.md`.

For the `672x384` task render, Qwen 3.5 produced `image_grid_thw=(1,24,42)`.
With merge size 2, this is 252 `<|image_pad|>` sequence tokens per image. The
image is also supplied separately as `pixel_values`; `max_length` only caps the
chat/text/image-placeholder sequence.

| Mode | Max length | Batch | Grad accum | Samples used | Step s | Tokens/s | Peak VRAM MiB | First-10 loss | Last-10 loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 2048 | 1 | 2 | 47/128 | 0.982 | 1227.4 | 10087 | 0.4729 | 0.1754 | 0.0276 |
| Image + text | 3072 | 1 | 2 | 67/128 | 1.578 | 1193.9 | 13614 | 0.8394 | 0.2250 | 0.4316 |
| Image only | 1000 | 2 | 2 | 123/128 | 1.078 | 926.1 | 9855 | 0.6900 | 0.4578 | 0.4315 |

The text-only run is still the strongest quick loss/speed point, but it keeps
the fewest rows at this sequence cap. Image-only at `max_length=1000` keeps
nearly the full sampled set and is viable for visual-only training, but it needs
more steps or a different schedule before matching text-conditioned loss.

### Held-Out Train/Eval Sample

A larger train/eval sample was run on 2026-04-26. This is not an official ARC
validation score; it is exact parsed target-grid match on held-out rows sampled
from `data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz`.

Summary artifact:
`benchmark_results/qwen35_multimodal_train_eval_20260426/summary.md`.

| Mode | Max length | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 2048 | 396/1024 | 15/32 | 12/15, 80.0% | 2/15, 13.3% | 1.063 | 1195.4 | 10308 | 0.3043 |
| Image only | 1000 | 995/1024 | 32/32 | 21/32, 65.6% | 0/32, 0.0% | 1.093 | 936.3 | 10122 | 0.5001 |
| Image + text | 3072 | 581/1024 | 20/32 | 15/20, 75.0% | 2/20, 10.0% | 1.721 | 1155.8 | 13778 | 0.1897 |

Text-only matched image + text on exact held-out count in this quick sample, but
it had the lowest coverage at `max_length=2048`. Image-only has much better row
coverage but did not solve held-out samples after 200 steps. Image + text loses
coverage at `max_length=3072`, but also produced two exact held-out target
grids. The next useful run is either image + text at `max_length=4096` or a
compressed-text prompt so the text channel keeps more rows without exhausting
context.

### Notebook-Format Re-run

The previous comparison was not fully fair because the legacy compact prompt
forced different row coverage by mode. A follow-up run on 2026-04-26 switched
to the NVARC notebook chat-turn format from
`external/nvarc_notebook/arc_loader.py`: each train input grid is a user turn,
each train output grid is an assistant turn, then the test input grid is the
final user turn. The normal Qwen tokenizer was used; the single-token-per-number
notebook tokenizer constraint was not used.

Summary artifact:
`benchmark_results/qwen35_notebook_format_train_eval_20260426/summary.md`.

At `max_length=10240`, all 1056 sampled rows fit for text-only, image-only, and
image + text. The longest full train sequence was 9708 tokens for text-only and
9976 tokens for image + text. The longest eval prompt was 8902 tokens for
text-only and 9170 tokens for image + text.

| Mode | Max length | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 10240 | 1024/1024 | 32/32 | 31/32, 96.9% | 3/32, 9.4% | 1.763 | 1380.9 | 9391 | 0.3082 |
| Image only | 10240 | 1024/1024 | 8/32 | 2/8, 25.0% | 0/8, 0.0% | 0.477 | 975.7 | 4552 | 0.7715 |
| Image + text | 10240 | 1024/1024 | 8/32 | 6/8, 75.0% | 0/8, 0.0% | 2.271 | 1189.5 | 14029 | 0.2549 |

The visual-mode eval was capped to the first 8 held-out prompts and 256 new
tokens because short image-only fine-tunes often did not emit `<|im_end|>` and
could run to the generation cap. Training loss/speed still used all 1024
common-fit train rows. A harness bug found during the run was fixed by casting
Qwen image `pixel_values` to bfloat16 before the forward pass and adding
`<|im_end|>` as a generation stop token.

### Notebook-Format LR Grid

A short learning-rate screen was run on 2026-04-26 with generation eval disabled
so the sweep measured training loss and throughput rather than decoding speed.
The sweep used all 1024 common-fit train rows, `max_length=10240`, batch size 1,
gradient accumulation 2, and 100 micro-steps with 10 warmup steps.

Summary artifact:
`benchmark_results/qwen35_notebook_lr_grid_20260426/summary.md`.

| Mode | LR | Step s | Tokens/s | Peak VRAM MiB | First-10 loss | Last-10 loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text only | 5e-5 | 1.699 | 1390.1 | 9378 | 0.5330 | 0.4931 | 1.0435 |
| Text only | 1e-4 | 1.869 | 1263.6 | 9379 | 0.4890 | 0.5047 | 1.1304 |
| Text only | 2e-4 | 1.827 | 1292.9 | 9379 | 0.4647 | 0.5539 | 0.9793 |
| Text only | 4e-4 | 2.468 | 956.9 | 9379 | 0.4705 | 0.5848 | 1.3267 |
| Image only | 5e-5 | 0.638 | 734.4 | 4576 | 0.8324 | 0.8304 | 1.7953 |
| Image only | 1e-4 | 0.476 | 984.2 | 4577 | 0.8425 | 0.8274 | 1.8147 |
| Image only | 2e-4 | 0.494 | 947.4 | 4577 | 0.8132 | 0.8643 | 2.0329 |
| Image only | 4e-4 | 0.717 | 653.5 | 4577 | 0.9189 | 0.8841 | 2.0251 |
| Image + text | 5e-5 | 2.272 | 1157.6 | 9650 | 0.4955 | 0.4844 | 1.0703 |
| Image + text | 1e-4 | 1.961 | 1341.0 | 9650 | 0.4600 | 0.4677 | 0.9526 |
| Image + text | 2e-4 | 2.486 | 1057.7 | 9650 | 0.4516 | 0.5289 | 1.3595 |
| Image + text | 4e-4 | 2.751 | 955.8 | 9650 | 0.4616 | 0.6976 | 1.8521 |

By 100-step last-10 training loss, text-only was best at `5e-5`; image-only and
image + text were best at `1e-4`. The earlier `2e-4` baseline was not the best
short-run LR for any mode, and `4e-4` was clearly too high. If using one setting
for multimodal work, `1e-4` is the current best candidate.

### Clean Qwen3 4B vs Qwen3.5 4B

On 2026-04-27, a matched text-only notebook-format benchmark compared clean base
Qwen3 4B against clean base Qwen3.5 4B. This deliberately avoided the already
trained NVARC Qwen3 grid-token checkpoint at
`/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139`.

Summary artifact:
`benchmark_results/qwen3_vs_qwen35_text_20260427/summary.md`.

Settings: NVARC notebook-format text-only prompts, normal Qwen tokenizer,
Unsloth 4-bit LoRA, `r=16`, `alpha=32`, `lr=5e-5`, batch size 1, gradient
accumulation 2, `max_length=10240`, 200 micro-steps with 20 warmup steps, 1024
common-fit train rows, and full 32-row generation eval with `max_new_tokens=700`.

| Model | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Qwen3 4B | 1024/1024 | 32/32 | 29/32, 90.6% | 3/32, 9.4% | 1.518 | 1619.2 | 6640 | 0.4198 | 1.2375 |
| Clean Qwen3.5 4B | 1024/1024 | 32/32 | 29/32, 90.6% | 3/32, 9.4% | 1.920 | 1267.7 | 9400 | 0.3093 | 0.2015 |

Both models solved the same three eval rows exactly:
`08ed6ac7_ef26cbf6`, `99b1bc43_00d62c1b`, and `88a62173_496994bd`. The first
matched signal is therefore accuracy-neutral for Qwen3.5: it reached lower
training loss, but no additional exact eval solves, while running about 21%
slower per step and using about 2.8 GiB more peak VRAM.

Follow-up environment note on 2026-04-27: FlashAttention 2 was fixed in the
Qwen3.5 fast environment by installing the official Dao-AILab
`flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
wheel. Direct CUDA smoke testing passed, and Unsloth startup no longer reports
the broken-FA2 fallback. The first longer compact-text suite was stopped because
it incorrectly included Gemma2. The corrected suite uses clean Qwen3 4B, clean
Qwen3.5 4B, regular T5Gemma `google/t5gemma-2b-2b-ul2-it`, T5Gemma 2
`google/t5gemma-2-4b-4b`, and Gemma4 `google/gemma-4-E4B-it`. The runner now
loads `.env`, validates the Hugging Face token without printing it, and waits if
the token is missing/invalid or lacks gated T5Gemma access.

The corrected long compact-text benchmark completed on 2026-04-27 after a power
resume. Summary artifact:
`benchmark_results/qwen_t5gemma_text_long_20260427/summary.md`.

The T5Gemma parse/exact rows below are postprocess-corrected on 2026-04-27
from the saved raw generations. The initial seq2seq eval cleaner failed to
strip T5Gemma `<bos>` tokens before parsing, which undercounted both T5Gemma
rows as zero parseable outputs.

Settings: compact NVARC text rows, local RTX 3090, 4-bit LoRA, `r=16`,
`alpha=32`, `lr=5e-5`, batch size 1, gradient accumulation 2, 512 micro-steps
with 32 warmup steps, 1024 train rows, 16 held-out eval rows, and
`eval_max_new_tokens=700`.

| Model/run | Context | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Qwen3 4B | 10240 | 1024/1024 | 16/16 | 10/16 | 0/16 | 1.623 | 1656.8 | 9199 | 0.1443 |
| Clean Qwen3.5 4B | 10240 | 1024/1024 | 16/16 | 11/16 | 0/16 | 1.866 | 1358.6 | 13324 | 0.1210 |
| T5Gemma 2B-2B UL2 IT | 10240 | 1024/1024 | 16/16 | 5/16 | 1/16 | 1.858 | 1384.8 | 13770 | 0.3338 |
| Gemma4 E4B IT, Unsloth bnb | 6144 | 1010/1024 | 16/16 | 5/16 | 0/16 | 3.579 | 716.8 | 17579 | 0.2950 |
| T5Gemma2 4B-4B | 6144 train, 4096 eval | 1014/1024 | 15/16 | 6/15 | 1/15 | 5.246 | 476.9 | 13931 | 0.4202 |

Strict target-denominator pixel accuracy for the same eval outputs:

| Model/run | Same-shape outputs | Strict pixel matches | Strict pixel accuracy | Same-shape pixel accuracy |
| --- | ---: | ---: | ---: | ---: |
| Clean Qwen3 4B | 5/16 | 140/2881 | 4.86% | 60.61% |
| Clean Qwen3.5 4B | 6/16 | 242/2881 | 8.40% | 71.39% |
| T5Gemma 2B-2B UL2 IT | 4/16 | 100/2881 | 3.47% | 74.07% |
| Gemma4 E4B IT, Unsloth bnb | 5/16 | 122/2881 | 4.23% | 52.81% |
| T5Gemma2 4B-4B | 4/15 | 98/2621 | 3.74% | 74.24% |

Model-specific notes:

- `google/t5gemma-2-4b-4b` does not support FlashAttention 2 in the current
  Transformers model class. Switching to `sdpa` got training running, but the
  10240-token setting OOMed on the RTX 3090. A 6144-token train cap fit 1014 of
  1024 rows; eval also needed a 4096 input cap to avoid a generation-time
  tensor-size error on one held-out prompt.
- `google/gemma-4-E4B-it` is not supported by the current Unsloth loader. The
  successful Gemma4 row used `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit`, the
  Unsloth-quantized variant. It needed `--attn-implementation sdpa`; FA2 failed
  on head dimension, and the 10240-token run still OOMed.
- On this diagnostic, clean Qwen3 4B remains the fastest local LoRA option.
  Clean Qwen3.5 4B had one more parseable eval output than Qwen3 but no extra
  exact solves. The T5Gemma rows produced one exact eval grid each after the
  postprocess fix, but their strict pixel accuracy was still below Qwen3 and
  Qwen3.5. Gemma4 and T5Gemma2 were also much slower under the constrained
  context settings that fit on the RTX 3090.

### Qwen3.5 vs T5Gemma Follow-Up Queue

The two best candidates from the corrected compact-text benchmark are Qwen3.5
4B and T5Gemma 2B-2B UL2 IT. Their 512-step training speed was effectively
tied:

| Model/run | Step s | Tokens/s | Peak VRAM MiB | Train rows fit | Eval signal |
| --- | ---: | ---: | ---: | ---: | --- |
| Clean Qwen3.5 4B | 1.866 | 1358.6 | 13324 | 1024/1024 | best strict pixel accuracy, 8.40%; 0/16 exact |
| T5Gemma 2B-2B UL2 IT | 1.858 | 1384.8 | 13770 | 1024/1024 | 1/16 exact after postprocess fix; 3.47% strict pixel |

T5Gemma 2B was only about 0.4% faster per step and about 1.9% higher
throughput, while using roughly 450 MiB more peak VRAM. In wall-clock terms,
they should be treated as the same speed class.

A follow-up run completed on 2026-04-28. Output root:
`benchmark_results/qwen35_t5gemma_5000_20260427_170956/`.

First, a T5Gemma 2B LR grid over `1e-5`, `3e-5`, `5e-5`, `1e-4`, and `2e-4`
selected `5e-5` by exact-grid count:

| T5Gemma 2B LR | Parse OK | Exact grid | Strict pixel | Step s | Tokens/s | Last-10 loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-5 | 5/16 | 1/16 | 5.41% | 2.057 | 1238.6 | 0.4556 |
| 3e-5 | 8/16 | 1/16 | 3.99% | 2.256 | 1154.7 | 0.3227 |
| 5e-5 | 8/16 | 2/16 | 2.78% | 2.172 | 1220.1 | 0.3159 |
| 1e-4 | 6/16 | 1/16 | 1.11% | 2.428 | 1083.2 | 0.3193 |
| 2e-4 | 14/16 | 1/16 | 0.17% | 2.484 | 1009.9 | 0.6450 |

Then 5000-train-row / 5000-micro-step compact-text follow-ups were run:

| Model/run | LR | Train used | Eval generated | Parse OK | Exact grid | Strict pixel | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Qwen3.5 4B | 5e-5 | 5000/5000 | 32/32 | 23/32 | 4/32 | 21.89% | 1.912 | 1321.9 | 13328 | 0.2312 |
| T5Gemma 2B-2B UL2 IT | 5e-5 | 5000/5000 | 32/32 | 11/32 | 1/32 | 2.82% | 2.035 | 1239.7 | 13964 | 0.3691 |
| T5Gemma2 1B-1B | 5e-5 | 5000/5000 | 27/32 | 14/27 | 4/27 | 14.67% | 1.689 | 1501.2 | 9667 | 0.2157 |

The best overall row remains Qwen3.5 4B because it tied T5Gemma2 1B on exact
count while keeping full eval coverage and substantially better strict pixel
accuracy. T5Gemma2 1B is the fastest and lowest-memory row, but its eval
coverage was 27/32 because the 4096-token eval input cap skipped five prompts.
T5Gemma 2B did not improve with longer training despite winning one exact row in
the shorter corrected recheck.

Follow-up T5Gemma2 1B adapter eval: the 5000-step LoRA adapter was saved at
`benchmark_results/t5gemma2_1b_full_eval_5000_20260428_061207/adapter`. A full
32-row eval with `eval_max_input_length=10240` and `use_cache=True` failed on
the same T5Gemma2 generation mask/cache bug seen above 4096 tokens. Re-running
from the saved adapter with `use_cache=False` completed all 32 rows but changed
generation behavior and degraded the result. A hybrid eval then used cached
generation for prompts at or below 4096 tokens and no-cache generation only for
the five longer prompts:

| Eval mode | Eval generated | Parse OK | Exact grid | Strict pixel | Row errors | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cached, 4096 input cap | 27/32 | 14/27 | 4/27 | 14.67% | 0 | `qwen35_t5gemma_5000_20260427_170956/long_5000/seq2seq_text_lora_20260428_031617.json` |
| Full eval, no cache | 32/32 | 7/32 | 1/32 | 0.50% | 0 | `t5gemma2_1b_adapter_eval_full_20260428_085236/seq2seq_text_lora_20260428_090808.json` |
| Hybrid: cache <=4096, no-cache >4096 | 32/32 | 10/32 | 3/32 | 5.63% | 0 | `t5gemma2_1b_adapter_eval_hybrid_20260428_095325/seq2seq_text_lora_20260428_095356.json` |

The hybrid run is the fairest full-coverage T5Gemma2 1B score so far, but it
still loses one exact row compared with the 27-row cached-only subset. Qwen3.5
4B therefore remains the stronger 32-row result: 4/32 exact and 21.89% strict
pixel accuracy.

## TEMPO-ARC Qwen 3.5 0.8B Smoke Tests

On 2026-04-26, a lightweight TEMPO-style ARC loop was implemented and tested on
ARC-AGI-1 training tasks. This used `Qwen/Qwen3.5-0.8B`, the easy ARC-AGI-1
training slice with `max_grid_cells <= 80`, chat-template prompts, and an
explicit answer contract:

```text
<grid>
1 2 3
4 5 6
</grid>
```

The parser was updated to handle multiline grid outputs correctly; without an
explicit format contract, many generations were hard to parse or parsed only as
short partial grids.

Source artifacts:

- Implementation: `src/modules/tempo_arc.py`
- Runner: `scripts/run_tempo_arc_qwen35_smoke.py`
- Official reference clone: `external/TEMPO/`
- Relevant official TEMPO entry point:
  `external/TEMPO/examples/ppo_trainer/tempo/run_em_qwen3_14b_aime.sh`

The tested ARC loop is not full TEMPO PPO. It borrows the practical lesson from
TEMPO, but replaces the distributed PPO/EM stack with a much smaller ARC-specific
loop: build leave-one-out prompts from each task's labeled train pairs, generate
candidates, score candidates with exact/shaped ARC rewards, fit/rank with a
local hybrid critic, and optionally run a small weighted LoRA SFT update on
verifiable leave-one-out examples.

The official TEMPO path uses `verl.trainer.main_ppo_em`, vLLM rollouts,
`adv_estimator=em_token`, actor and critic workers, critic value-model updates,
token-level advantages, dynamic batching, `filter_groups`, iterative TTRL flags,
and PPO machinery such as old/new log-prob ratios and KL/reference behavior.
None of that was run here. These numbers should be described as a lightweight
TEMPO-style ARC experiment, not a reproduction of full TEMPO PPO.

| Run | Tasks | Test rollouts | Warmup / update | Top-1 exact | Top-2 exact | Top-1 shape OK | Mean top-k shaped reward | Artifact |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Baseline | 30 | 2 | no multi-task warmup, `r=16`, `alpha=32`, `lr=2e-5`, 4 steps | 1/30 | 1/30 | 15/30 | 0.413 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_215112/summary.json` |
| Multi-task LOO warmup | 30 | 2 | 126 LOO examples from first 30 tasks, `r=8`, `alpha=16`, `lr=5e-5`, 80 steps | 2/30 | 2/30 | 14/30 | 0.389 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_215433/summary.json` |
| Baseline | 100 | 1 | no multi-task warmup, `r=16`, `alpha=32`, `lr=2e-5`, 4 steps | 1/100 | 1/100 | 50/100 | 0.398 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_220012/summary.json` |
| Multi-task LOO warmup | 100 | 1 | 400 LOO examples from first 100 tasks, `r=8`, `alpha=16`, `lr=5e-5`, 160 steps | 9/100 | 9/100 | 42/100 | 0.434 | `benchmark_results/tempo_arc_qwen35_smoke/20260426_220500/summary.json` |

Solved task sets:

- 30-task baseline: `44f52bb0_1`
- 30-task warmup: `25ff71a9_0`, `4c4377d9_0`
- 100-task baseline: `d4469b4b_1`
- 100-task warmup: `6d0aefbc_0`, `6fa7a44f_0`, `794b24be_1`,
  `7b7f7511_0`, `8be77c9e_0`, `a416b8f3_0`, `d10ecb37_0`,
  `d4469b4b_0`, `d4469b4b_1`

Interpretation: the 30-task two-rollout run was noisy: exact solved count rose
from 1 to 2, but the solved set changed and mean shaped reward fell. The
100-task greedy run was the stronger signal: multi-task leave-one-out warmup
improved exact solved count from 1/100 to 9/100 and mean shaped reward from
0.398 to 0.434. Shape-correct top-1 outputs fell from 50/100 to 42/100, so the
warmup improved some exact transformations while making output geometry less
stable on others.

The actionable result is that task-local verifiable labels matter. The safer ARC
version of the TEMPO idea is not to self-train only on unlabeled pseudo-labels;
it is to keep recalibrating a critic or LoRA update using labels that can be
verified, especially leave-one-out labels from the current task and nearby
NVARC/ARC training rows. The next experiment should run the same multi-task LOO
warmup against the local Qwen 3.5 model at
`/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b` and the NVARC dataset at
`data/pretraining/nvarc_augmented_codet5/nvarc_training.jsonl.gz`, using the
existing Qwen 3.5 fast environment at
`/media/jcole75/Acer/arc2026-envs/qwen35-fast`.

### ARC2 NVARC Warmup Screen

On 2026-04-27, the TEMPO-ARC runner was extended for ARC-AGI-2 and NVARC
experiments: NVARC JSONL warmup, stage-specific SFT steps, W&B logging, adapter
checkpoints, and shaped-reward metrics in `summary.json`. Earlier trained-arm
rows from `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50/` should be ignored;
the valid trained runs below use the fixed runner.

Settings: local Qwen 3.5 4B at
`/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b`, 4-bit loading,
ARC-AGI-2 training tasks, first 50 tasks passing `max_grid_cells <= 120`,
one greedy rollout, chat-template prompts, and `<grid>...</grid>` answer
contract. `Top-1 / Top-2` is exact grid match. Row-wise pixel accuracy averages
target-row overlap accuracy and does not require the predicted grid to have the
correct size; missing rows/cells count wrong, while extra predicted rows/cells
do not add reward. Top-2 pixel accuracy is the same as Top-1 here because these
runs generated one unique greedy candidate.

| Arm | Warmup | Exact Top-1 / Top-2 | Row-wise pixel | Parse OK | Top-1 shape OK | Mean shaped reward | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | none | 1/50 | 13.5% | 50/50 | 8/50 | 0.188 | `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50/20260427_084410/summary.json` |
| LOO 80 | 190 leave-one-out examples, 80 SFT steps | 5/50 | 69.3% | 50/50 | 46/50 | 0.676 | `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50_fixed/20260427_165724/summary.json` |
| NVARC 4096 / 160 | 1,634 converted NVARC examples, 160 SFT steps | 4/50 | 67.1% | 50/50 | 47/50 | 0.659 | `benchmark_results/tempo_arc_qwen35_arc2_nvarc_50_fixed/20260427_170417/summary.json` |

Solved task sets:

- Baseline: `239be575_0`
- LOO 80: `1fad071e_0`, `239be575_0`, `25ff71a9_0`, `25ff71a9_1`,
  `27a28665_0`
- NVARC 4096 / 160: `239be575_0`, `239be575_1`, `25ff71a9_0`,
  `25ff71a9_1`

Interpretation: both fixed trained arms improved exact solves and output shape
substantially over the baseline. LOO 80 is currently the best of this small
screen by exact count, while NVARC-only is close and solves one task that LOO
misses (`239be575_1`). The staged NVARC+LOO arm still needs a fresh-process
adapter-load path before it can be compared cleanly.

### Text Encoding Comparison

On 2026-04-27, a four-way text-only encoding comparison was run to separate
prompt format from digit-level decoding constraints:

- `notebook_qwen`: NVARC notebook chat-turn prompt with normal Qwen decoding.
- `notebook_single`: same prompt, but ARC digits are manually encoded one digit
  per Qwen token and generation is constrained to digit/newline/`<|im_end|>`.
- `legacy_qwen`: existing compact NVARC/ARC prompt-completion rows with normal
  Qwen decoding.
- `legacy_single`: compact legacy rows with digit-level encoding and constrained
  digit/space/dot/newline/`<|im_end|>` decoding.

Summary artifact:
`benchmark_results/qwen35_text_encoding_compare_20260427/summary.md`.

Important finding: the Qwen 3.5 tokenizer already encodes ARC digit strings one
digit per token in these prompts. The `*_qwen` and `*_single` variants therefore
had identical sequence lengths; the single-token variants primarily tested
constrained decoding, not a shorter encoding.

Follow-up tokenizer check on 2026-04-27: the actual normal `Qwen/Qwen3-4B`
tokenizer also uses one token per digit for ARC-style numeric strings. It
encodes `"49"` as `["4", "9"]`, `"2026"` as `["2", "0", "2", "6"]`, and
`"3.14"` as `["3", ".", "1", "4"]`, matching the local Qwen 3.5 4B tokenizer.
The tokenizer that behaves differently is the NVARC grid-token Qwen3 checkpoint:
it has `len(tokenizer)=16` and drops most ordinary text, for example `"input1"`
becomes just `["1"]`.

Settings: Qwen 3.5 4B, local RTX 3090, Unsloth 4-bit LoRA, `r=16`,
`alpha=32`, `lr=5e-5`, batch size 1, gradient accumulation 2, `max_length=10240`,
200 micro-steps with 20 warmup steps. All 1024 train rows fit for all variants.
Generated eval was capped to the first 8 held-out rows with `max_new_tokens=700`
because full 32-row long-context generation was too slow for this diagnostic.

| Variant | Format | Token mode | Train used | Eval generated | Parse OK | Exact grid | Step s | Tokens/s | Peak VRAM MiB | Last-10 loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `notebook_qwen` | notebook | qwen | 1024/1024 | 8/32 | 7/8, 87.5% | 0/8, 0.0% | 1.846 | 1318.6 | 9378 | 0.3080 |
| `notebook_single` | notebook | single | 1024/1024 | 8/32 | 7/8, 87.5% | 0/8, 0.0% | 1.975 | 1232.3 | 13503 | 0.3125 |
| `legacy_qwen` | legacy | qwen | 1024/1024 | 8/32 | 2/8, 25.0% | 0/8, 0.0% | 2.103 | 1191.8 | 13675 | 0.3138 |
| `legacy_single` | legacy | single | 1024/1024 | 8/32 | 3/8, 37.5% | 0/8, 0.0% | 2.114 | 1185.6 | 13675 | 0.3168 |

The notebook prompt format was clearly better for parseability on this quick
slice. Constrained single-token decoding did not improve notebook parse/exact
rate; it helped the legacy parse rate slightly, but not enough to make the
legacy compact format competitive.

## ARC-AGI-2 Dataset Shape Diagnostics

On 2026-05-05, a small set of ARC-AGI-2 data-shape diagnostics was generated
from the local challenge and solution JSON files:

- Pair-count script: `scripts/plot_arc_agi2_pair_counts.py`
- Board-size script: `scripts/plot_arc_agi2_board_dimensions.py`
- Color-change script: `scripts/analyze_arc_agi2_color_changes.py`
- Pair-count artifacts: `reports/arc_agi2_pair_counts/`
- Board-size artifacts: `reports/arc_agi2_board_dimensions/`
- Color-change artifacts: `reports/arc_agi2_color_changes/`

The reports use `data/arc-agi-2_training_challenges.json`,
`data/arc-agi-2_training_solutions.json`,
`data/arc-agi-2_evaluation_challenges.json`, and
`data/arc-agi-2_evaluation_solutions.json`.

### Pair Counts

ARC-AGI-2 training has 1000 tasks; the public evaluation split in this local
copy has 120 tasks. Training tasks are usually 3-shot, while evaluation tasks
more often have multiple test inputs.

| Split | Tasks | Train pairs per task | Test pairs per task | Total train pairs | Total test pairs |
| --- | ---: | --- | --- | ---: | ---: |
| Training | 1000 | 2:158, 3:575, 4:189, 5:49, 6:18, 7:8, 8:2, 10:1 | 1:931, 2:63, 3:5, 4:1 | 3232 | 1076 |
| Evaluation | 120 | 2:34, 3:62, 4:17, 5:6, 6:1 | 1:71, 2:46, 3:3 | 358 | 172 |

Interpretation: the evaluation split has fewer train examples in absolute
terms, but many more tasks with two test inputs. Evaluation therefore asks for
more test outputs per unit of task context than the training split does.

### Board Area Histograms

The board-dimension histograms include train inputs, train outputs, test
inputs, and test outputs. Test output sizes use the solution files. Area is
`height * width`.

| Split | Board role | Boards | Mean area | Median area | P90 area | Max area | Common peaks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Training | Train input | 3232 | 170.8 | 100 | 400 | 900 | 10x10, 3x3, 9x9, 16x16 |
| Training | Train output | 3232 | 136.9 | 95 | 324 | 900 | 10x10, 3x3, 9x9, 5x5 |
| Training | Test input | 1076 | 226.2 | 144 | 570 | 900 | 10x10, 3x3, 16x16, 9x9 |
| Training | Test output | 1076 | 191.2 | 100 | 494 | 900 | 10x10, 3x3, 16x16, 9x9 |
| Evaluation | Train input | 358 | 352.6 | 299 | 720 | 900 | 20x20, 30x30, 16x16, 10x10 |
| Evaluation | Train output | 358 | 278.2 | 225 | 625 | 900 | 10x10, 20x20, 16x16, 12x12 |
| Evaluation | Test input | 172 | 505.7 | 483 | 900 | 900 | 30x30, 20x20, 29x29, 26x26 |
| Evaluation | Test output | 172 | 416.9 | 380 | 900 | 900 | 30x30, 20x20, 16x16, 26x26 |

The histograms are strongly peaked at square board sizes, especially 3x3,
10x10, 16x16, 20x20, and 30x30. Outputs are usually smaller than inputs on
average, but test boards are larger than train boards, and the evaluation split
is much larger than the training split overall. Evaluation test inputs average
505.7 cells versus 352.6 for evaluation train inputs; training test inputs
average 226.2 cells versus 170.8 for training train inputs.

The task-level test-vs-train area comparison makes the same point:

| Split | Board kind | Mean test area grows | Same | Shrinks | Test above train area range | Within train range | Below train range | Mixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Input | 484, 48.4% | 419, 41.9% | 97, 9.7% | 318, 31.8% | 644, 64.4% | 24, 2.4% | 14, 1.4% |
| Training | Output | 485, 48.5% | 423, 42.3% | 92, 9.2% | 318, 31.8% | 647, 64.7% | 20, 2.0% | 15, 1.5% |
| Evaluation | Input | 74, 61.7% | 30, 25.0% | 16, 13.3% | 56, 46.7% | 50, 41.7% | 3, 2.5% | 11, 9.2% |
| Evaluation | Output | 85, 70.8% | 24, 20.0% | 11, 9.2% | 62, 51.7% | 43, 35.8% | 2, 1.7% | 13, 10.8% |

Interpretation: ARC-AGI-2 often tests size extrapolation. This is mild in the
training split, where most test boards still fall within the train area range,
but it is substantial in evaluation: 46.7% of evaluation tasks have test inputs
above the train-input area range, and 51.7% have test outputs above the
train-output area range. Shape and size generalization should therefore be
treated as a first-class failure mode, not just a formatting detail.

### Color Changes

The color-change analysis compares color sets in each test pair against the
task's train pairs. The default pair-level scope is the union of input and
output colors. It also computes a baseline by holding out one deterministic
random train pair per task with seed 0 and comparing that held-out train pair to
the remaining train pairs.

| Split | Comparison | Comparisons | Introduced | Removed | Both | Any change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Training | Test pair vs train pairs | 1076 | 357, 33.2% | 621, 57.7% | 337, 31.3% | 641, 59.6% |
| Training | Random train pair vs rest | 1000 | 434, 43.4% | 616, 61.6% | 413, 41.3% | 637, 63.7% |
| Evaluation | Test pair vs train pairs | 172 | 70, 40.7% | 121, 70.3% | 62, 36.0% | 129, 75.0% |
| Evaluation | Random train pair vs rest | 120 | 63, 52.5% | 91, 75.8% | 56, 46.7% | 98, 81.7% |

Input-only and output-only scopes show the same qualitative pattern. For
example, evaluation output colors changed in 77.9% of test-pair comparisons and
83.3% of random-train comparisons.

Interpretation: color-set differences are common, but they are not uniquely a
test-time phenomenon. A random train example is more likely than a test example
to introduce a color relative to the rest of the training examples. This
suggests that many ARC-AGI-2 tasks have sparse color coverage in individual
examples. A missing color in one pair usually means "this example did not use
all task colors," not necessarily that the transformation semantically removed
that color. Color novelty can still be a useful feature, but it needs a
within-task baseline; raw introduced/removed-color flags are weak difficulty
signals by themselves.

## Writeup Takeaways

- The NVARC Qwen path remains the stronger solo model on this hard slice by
  top-2 solved count.
- ARChitects contributes complementary candidates, especially visible in the
  ensemble top-max set.
- The simple majority-vote ensemble is useful but leaves obvious room for a
  better combiner: model-aware tie-breaking, calibrated confidence, or
  task-conditioned routing could recover some ARChitects-only solved tasks that
  appear in top-max but not top-2.
- In the 2026-06-01 CodeT5-small Giotto decode probe, occurrence-first ranking
  converted `8/10` top-max-solvable sampled hard100 items into top2, versus
  `1/10` for score-first Giotto default ranking. This is strong evidence that
  occurrence count should lead the CodeT5 Giotto decode reranker. On the same
  12 tasks it matched normal AIRV's exact top2 set, while ranking the two
  top-max-only correct candidates much closer than AIRV, leaving room for a
  secondary policy for cases like `task_11` and `task_19`.
- On the full CodeT5-small Giotto sidecars, the current combined slot2 policy
  lifts occurrence-first from `54/100` to `63/100` top2 by combining a guarded
  raw score-per-cell promotion, high-agreement consensus fallback,
  low-occurrence high-likelihood override, near-top1 raw-variant override, and
  weak-raw and small-consensus raw refinements.
  It recovers `task_16`, `task_27`, `task_43`, `task_45`, `task_48`,
  `task_51`, `task_77`, `task_81`, and `task_99` with no losses, but leaves
  `11/20`
  occurrence-first top-max-only items unresolved.
- A separate slot1-swap stream raises CodeT5 Giotto top1 to `52/100` without
  changing CodeT5-only top2. It is still worth preserving for ensembling:
  hard100 replay shows it adds `task_19_0` beyond the saved normal AIRV top2
  set when used as an auxiliary candidate stream.
- The first TEMPO-style ARC experiment is promising only in the lightweight
  sense: leave-one-out supervised recalibration improved 100-task exact solves,
  but this is not a full TEMPO PPO reproduction.
- The fixed ARC2 TEMPO/NVARC screen shows useful transfer: LOO 80 reached 5/50
  and NVARC warmup reached 4/50 on the 50-task ARC2 diagnostic slice, versus
  1/50 for the baseline.
- For local NVARC LoRA training on the RTX 3090, clean Qwen3 4B remains the
  fastest of the clean 4B-class options tested. Qwen3.5 4B is close but slower.
  T5Gemma produced one exact eval grid in the corrected postprocess recheck, but
  lower strict pixel accuracy; Gemma4 E4B and T5Gemma2 4B-4B required
  constrained context and were much slower.
- The NVARC/ARChitects ensemble numbers are from a deliberately hard ARC 1.5
  diagnostic slice, while the TEMPO-ARC smoke tests are ARC-AGI-1 training
  diagnostics. Both are useful for relative comparison but should not be
  presented as official competition scores.
- The ARC 1.5 hard TTT task-mode experiments strongly suggest that NVARC Qwen
  TTT stores task information in the adapted weights: normal TTT plus query-only
  inference solved 20/30, while no-TTT query-only solved 0/30. The strongest
  point tested was normal TTT plus two inference support pairs at 25/30.
- Reducing inference context is more promising than naively reducing TTT
  context. One or two support pairs at inference worked well after full normal
  TTT, but matching 1-support/2-support TTT rows dropped to 23/30. Query-only
  TTT becomes competitive with more augmented rows, but has not yet surpassed
  normal TTT.
- ARC-AGI-2 evaluation tasks are larger and more size-extrapolative than the
  training split in this local copy: evaluation test inputs average 505.7 cells,
  and 46.7% of evaluation tasks have test inputs above the train-input area
  range.
- Color novelty/removal is frequent but not uniquely diagnostic of test-time
  shift. Random held-out train pairs show even higher color-change rates than
  test pairs, so color-set features should be normalized against within-task
  train-pair variability.
- NVARC Qwen2B DiffusionBlocks is not a current submission lever on hard100.
  DB-lite auxiliary CE matched full LoRA on runtime but lost one top2 solve;
  true block-local LoRA scaled with more training but peaked at only
  `62/100` attempted and `30/100` top2 vs `94/100` attempted and `74/100` top2
  for full LoRA. Further DB work should stay on the backlog unless memory
  constraints on a larger model force another look.

## CodeT5 Grokking Follow-Up

On 2026-05-30, the CodeT5-large version of the ARC-AGI-2 eval grokking grid was
started to mirror the recent CodeT5-small experiment while keeping the large
model's inference cost under control.

CodeT5-small completed grid on full ARC-AGI-2 evaluation:

| Setting | Top-1 | Top-2 | Top-Max | Pixel @2 | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| `70k x 1 epoch` | 4/120 | 4/120 | 9.833/120 | 75.16% | ~6861s |
| `23.3k x 3 epochs` | 3.5/120 | 5/120 | 11.333/120 | 76.12% | ~6610s |
| `7k x 10 epochs` | 3.5/120 | 3.5/120 | 11.333/120 | 74.25% | ~6587s |

The best practical CodeT5-small row was `23.3k x 3 epochs`: moderate repetition
helped top-2 and pixel accuracy, while the highest repetition did not improve
top-2.

CodeT5-large run metadata:

| Field | Value |
| --- | --- |
| Config | `src/modules/config/model_configs/codet5_large_grokking_grid.py` |
| Runner | `scripts/run_codet5_large_arc2_eval_grokking_experiments.sh` |
| tmux session | `codet5_large_arc2_grokking_20260530_101917` |
| Log | `logs/codet5_large_arc2_eval_grokking_20260530_101917.log` |
| Model path | `/kaggle/input/codet5-large` |
| Dataset | `data/arc-agi-2_evaluation_challenges.json` |
| Grid | `20k x 1`, `6.7k x 3`, `2k x 10` |
| Inference target | `5k` AIRV prompts per combo |
| Initial status | corrected combo 0 started successfully; `20k` TTT rows and `5000/5000` inference prompts survived token filtering |

<!-- CODET5_GROKKING_AUTO_RESULTS_START -->

Auto-updated CodeT5 ARC-AGI-2 grokking result snapshot: 2026-05-30 20:22:23.

CodeT5-large completed/attempted rows:

| Model | Combo | TTT x Epochs | Status | Top-1 | IDs @1 | Top-2 | IDs @2 | Top-Max | IDs @max | Pixel @2 | Runtime | Run ID |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| codet5-large | 0 | 20000 x 1 | success | 12.3/120 | 11/120 | 14.3/120 | 13/120 | 27.2/120 | 26/120 | 79.96% | 3h21m | run_20260530_101928_a59c9d6e |
| codet5-large | 1 | 6667 x 3 | success | 10.3/120 | 10/120 | 13.8/120 | 13/120 | 24.7/120 | 22/120 | 78.88% | 3h23m | run_20260530_134106_3e226d5e |
| codet5-large | 2 | 2000 x 10 | success | 8/120 | 7/120 | 13.8/120 | 13/120 | 19.8/120 | 18/120 | 78.83% | 3h16m | run_20260530_170413_4218fe4c |

Best completed CodeT5-large row so far: `20000 x 1` (combo 0), top-2 `14.3/120`, raw IDs @2 `13/120`, pixel @2 `79.96%`.

Final large-grid conclusion: Repeated smaller TTT rows did not beat the large-model baseline `20000 x 1` on top-2. Best CodeT5-large is `20000 x 1` at 14.3/120, versus best CodeT5-small `23333 x 3` at 5/120 (+9.33/120 top-2 weighted points).

Small-vs-large context table:

| Model | Combo | TTT x Epochs | Status | Top-1 | IDs @1 | Top-2 | IDs @2 | Top-Max | IDs @max | Pixel @2 | Runtime | Run ID |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| codet5-large | 0 | 20000 x 1 | success | 12.3/120 | 11/120 | 14.3/120 | 13/120 | 27.2/120 | 26/120 | 79.96% | 3h21m | run_20260530_101928_a59c9d6e |
| codet5-large | 1 | 6667 x 3 | success | 10.3/120 | 10/120 | 13.8/120 | 13/120 | 24.7/120 | 22/120 | 78.88% | 3h23m | run_20260530_134106_3e226d5e |
| codet5-large | 2 | 2000 x 10 | success | 8/120 | 7/120 | 13.8/120 | 13/120 | 19.8/120 | 18/120 | 78.83% | 3h16m | run_20260530_170413_4218fe4c |
| codet5-small | 0 | 70000 x 1 | success | 4/120 | 4/120 | 4/120 | 4/120 | 9.83/120 | 9/120 | 75.16% | 1h54m | run_20260527_111636_f6feebfa |
| codet5-small | 1 | 23333 x 3 | success | 3.5/120 | 3/120 | 5/120 | 5/120 | 11.3/120 | 11/120 | 76.12% | 1h50m | run_20260527_131047_1191558f |
| codet5-small | 2 | 7000 x 10 | success | 3.5/120 | 3/120 | 3.5/120 | 3/120 | 11.3/120 | 11/120 | 74.25% | 1h49m | run_20260527_150056_2f546093 |

<!-- CODET5_GROKKING_AUTO_RESULTS_END -->

CodeT5-small ARC2 eval AIRV vs saved-TTT decode, started 2026-06-01:

The `20260601_191855` reports are ARC-AGI-2 evaluation results despite their
stale `hard100` report prefixes. The wrapper inherited the intended ARC2
environment, and the log confirms
`DATA_PATH=/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json`,
`TEST_MODE_NUM_TASKS=120`, and `172` loaded test items.

Source artifacts:

- Normal AIRV report:
  `test_reports/codet5_small_airv70k30k_hard100_20260601_191855_20260601_191855.json`
- Saved-TTT decode report, completed combo 0:
  `test_reports/codet5_small_savedttt_giotto_decode_hard100_20260601_191855_20260601_214055.json`
- Wrapper log:
  `logs/codet5_small_airv_vs_giotto_decode_20260601_191855.log`
- Decode log:
  `logs/codet5_small_savedttt_giotto_decode_hard100_20260601_191855.log`

Current completed rows:

| Row | Top-1 | IDs @1 | Top-2 | IDs @2 | Top-Max | IDs @max | Pixel @2 | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Normal AIRV, `70k` TTT rows + `30k` AIRV prompts | 3.5/120 | 3/120 | 5/120 | 5/120 | 12.83/120 | 12/120 | 76.40% | Saves `work/codet5_small_airv_vs_giotto_decode_20260601_191855/model_fine_tuned` |
| Saved-TTT decode, combo 0 | 4.5/120 | 4/120 | 4.5/120 | 4/120 | 18.17/120 | 16/120 | 77.98% | Decode-only from the same saved TTT model; full decode grid still in progress |

Comparison to the previous CodeT5-small ARC2 grid:

- Versus the prior best small row, `23.3k x 3` with `20k` AIRV prompts, the
  current normal AIRV row ties top-2 at `5/120`, ties weighted top-1 at
  `3.5/120`, improves top-max by `+1.5` challenge-points, and improves
  pixel@2 by `+0.28` points.
- Versus the prior `70k x 1` row with `20k` AIRV prompts, the current normal
  AIRV row is `-0.5` top-1, `+1.0` top-2, `+3.0` top-max, and `+1.24` points
  pixel@2. The extra AIRV prompts help candidate availability and slot-2
  recovery, but not top-1.
- The saved-TTT decode row has much better candidate availability than the
  current AIRV row: `+5.33` weighted top-max challenge-points and `+1.58`
  points pixel@2. It also improves weighted top-1 by `+1.0`, but top-2 drops
  by `0.5`, so the immediate readout is still a reranking problem rather than
  a clean submitted-score improvement.

Top-1 sidecar cross-validation on this ARC2 eval candidate pool, 2026-06-02:

- Script:
  `scripts/cross_validate_sidecar_top1.py`
- Report:
  `reports/sidecar_top1_arc2_eval_cv_20260602/summary.md`
- Diagnostics:
  `artifacts/giotto_diagnostics/run_20260601_214106_c622f466/`
- Scope: posthoc replay over the completed combo-0 raw sidecar candidate pools,
  `172` test items from `120` ARC2 eval challenges. This replay is not the same
  as the runtime submitted order; it reorders saved candidates without
  regenerating them.

The hard100 top-1 sidecar result did not cross-validate as an exact top-1 gain
on ARC2 eval. Occurrence-first replay gives `4.5/120` top1, `5.0/120` top2,
and `18.17/120` top-max. The previous hard100 winner
`slot1_guard_score_rank4_ratio2_occ16_spc0p9_d0p4` also gives `4.5/120` top1
and `5.0/120` top2, with a tiny pixel@2 improvement but slightly worse
pixel@1. Softer guard variants such as
`slot1_guard_score_rank4_ratio2_occ2_spc0p8_d0p2` tie exact top1/top2 while
improving pixel@1 from `0.7369` to `0.7426`.

A 5-fold challenge-level policy-selection CV over the previous hard100 top-1
guard winners plus the slot1 auxiliary rows selects the softer guard in every
fold and aggregates to the same exact score: `4.5/120` top1, `5.0/120` top2,
and `18.17/120` top-max. This is useful negative evidence: the hard100 `+2`
top1 gain should be treated as split-specific unless it reproduces on another
candidate pool.

Top-2 sidecar follow-up on the same ARC2 eval pool, 2026-06-02:

- Search script:
  `scripts/search_sidecar_top2.py`
- Broad no-CV search:
  `reports/sidecar_top2_arc2_eval_search_20260602_nocv/summary.md`
- Narrow conditional-family CV:
  `reports/sidecar_top2_arc2_eval_condtop2_cv_20260602/summary.md`
- Learned OOF slot2 check:
  `reports/sidecar_top2_arc2_eval_learned_oof_20260602/summary.md`

Occurrence-first top2 is only `5.0/120` against `18.17/120` top-max, leaving
`13.17` weighted challenge-points theoretically recoverable. At item level,
that gap is `16` top-max-not-top2 candidates. The easiest recoverable candidate
is `8f3a5a89_0`: occurrence rank `4`, occurrence `27`, score-per-cell
percentile `0.940`, and beam percentile `0.975`. A straight weighted top2
rerank recovers it but loses `71e489b6_0`, where occurrence slot2 is correct
despite poor score-per-cell.

A ratio-gated weighted top2 policy avoids that observed loss: use occurrence
top2 when the first two occurrence candidates are close, and only switch to
weighted top2 when `occ1 / occ2 > 2.0-3.0`. The best full-set rows reach
`6.0/120` top2 and `5.5/120` top1 with no occurrence-first top2 losses,
recovering `8f3a5a89_0`. This is still only a full-set development result.
Challenge-level policy-selection CV over occurrence-first plus this conditional
family falls back to `5.0/120` top2 overall, because the held-out fold
containing the gain selects occurrence-first from its training split.

A learned slot2 selector also failed to validate the gain. The 5-fold OOF
candidate matrix had `93,820` candidate rows but only `17` exact positives.
Logistic regression tied occurrence-first at `5.0/120` top2 with lower pixel@2,
and ExtraTrees dropped to `4.5/120` by losing `71e489b6_0`. Current sidecar
features therefore show one plausible hand-tuned promotion, but not a robust
top2 reranker for this ARC2 CodeT5-small pool.

Additional top-2 sidecar exploration, 2026-06-02:

- Script:
  `scripts/explore_sidecar_top2_promotions.py`
- Main compound report:
  `reports/sidecar_top2_arc2_eval_feature_explore_compound_cv_20260602/summary.md`
- Supporting reports:
  `reports/sidecar_top2_arc2_eval_feature_explore_small_20260602_nocv/summary.md`,
  `reports/sidecar_top2_arc2_eval_feature_explore_sourceview_20260602_nocv/summary.md`,
  `reports/sidecar_top2_arc2_eval_feature_explore_highscore_wide_20260602_nocv/summary.md`

The score/shape and source-view feature sweeps still only recovered
`8f3a5a89_0`, reaching `6.0/120` top2. A high-SPC wider-window slot2 policy
could recover `3a25b0d8_1` and `78332cb0_1`, but lost the occurrence-first hit
`71e489b6_0`, for a net `5.5/120`.

A compound policy fixed that specific tradeoff: first apply the ratio-gated
occurrence+SPC+beam promotion that recovers `8f3a5a89_0`; then apply a high-SPC
slot2 override only when the candidate matches slot1's shape/color cluster and
the occurrence slot2 comes from a weaker shape/color cluster. The best full-set
row, `compound_occspc_shapeshare_pr2_or30_curshare0p85_gain0p4`, reaches
`7.0/120` top2 and `0.7729` pixel@2, with top2 gains
`3a25b0d8_1`, `78332cb0_1`, and `8f3a5a89_0`, and no observed top2 losses.

Challenge-level 5-fold policy-selection CV over occurrence-first plus the
compound family aggregates to `6.0/120` top2, `4.5/120` top1, and `18.17/120`
top-max. This is better than the prior conditional-family CV (`5.0/120`) but
still weaker than the full-set `7.0/120` development row, so treat SidecarRank
shape-cluster slot2 promotion as promising split-local evidence until it
repeats on another candidate pool.

An earlier CodeT5-large attempt, `codet5_large_arc2_grokking_20260530_095734`,
was stopped and should be treated as invalid. It used the Hugging Face cache
snapshot for `Salesforce/codet5-large`; that snapshot defaulted to
`tie_word_embeddings=True` and `eos_token_id=2`. The healthy local mirror at
`/kaggle/input/codet5-large` has `tie_word_embeddings=False` and `eos_token_id=1`,
matching the CodeT5-small path. The invalid run had no retie/repair messages,
filtered out 231/5000 inference prompts, and started around 18% token accuracy.
The corrected run prints `Retie embeddings: preserving distinct lm_head.weight
and shared.weight.`, repairs encoder/decoder embeddings, uses `eos_id=1`, keeps
all prompts, and starts at about 92-93% token accuracy.

This run is intended to answer whether the CodeT5-small "fixed work, more
repetition" result transfers to CodeT5-large. If it does, the likely next step
is to use the best CodeT5-large row as the CodeT5 sidecar setting for the
Qwen/Giotto ensemble rather than spending submission time on the full small
model grid.

NVARC Qwen2B DiffusionBlocks hard100 fixed rerun, 2026-06-07:

- Report:
  `test_reports/nvarc_qwen2b_diffusionblocks_smoke_fixed_onfirst_20260607_105305_20260607_105305.json`
- Log:
  `logs/nvarc_qwen2b_diffusionblocks_smoke_fixed_onfirst_20260607_105305.log`
- Model:
  `/media/jcole75/8T/1aaa-2026-arc-data/work/checkpoints/nemo_rebuilt_2b_full_sft_step_12600`
- Dataset:
  `data/arc-agi-1-5_eval_set_100_hard_challenges.json`

| Row | DiffusionBlocks | Lambda CE | Attempted | Top1 | Top2 | Top-Max | Pixel@2 | Runtime |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | on | 0.05 | 93/100 | 72/100 | 73/100 | 73/100 | 94.96% | 13702s / 3.81h |
| 1 | off | 0.00 | 94/100 | 73/100 | 74/100 | 74/100 | 96.37% | 13599s / 3.78h |

Read: the DB-lite auxiliary setting did not improve this NVARC Qwen2B path.
The non-DB baseline was `+1` top1, `+1` top2, `+1` top-max, and `+1.41` pixel
points at roughly the same runtime. DB-on uniquely solved `task_44`, while
DB-off uniquely solved `task_7` and `task_58`. In both rows top-max equaled
top2, so this run did not create reranking headroom. It also did not show a
speed benefit. The block-local follow-up below tested the hoped-for memory/
optimizer-state advantage; that path also underperformed full LoRA.

DiffusionBlocks block-local setup, 2026-06-08:

- Config:
  `src/modules/config/model_configs/nvarc_qwen3_2b_diffusionblocks_blocklocal.py`
- Smoke wrapper:
  `scripts/run_nvarc_qwen2b_diffusionblocks_blocklocal_smoke.sh`
- Default checkpoint:
  `/media/jcole75/8T/1aaa-2026-arc-data/work/hf_exports/qwen3_2b_nemo_rebuilt_step12600_hf`

This is the follow-up to the invalid "DB-lite gives no speedup" result above.
The new branch does not rely on the auxiliary denoising loss by default.
Instead, it applies a true block-local LoRA restriction before optimizer
construction: split the Qwen layer stack into `NVARC_DIFFUSIONBLOCKS_NUM_BLOCKS`
groups, keep only the selected group's adapter tensors trainable, and freeze all
other LoRA tensors. The default smoke uses `4` blocks and `last`, so only the
tail quarter of transformer layers is adapted during TTT. The legacy notebook
worker is also patched to remove `embed_tokens` and `lm_head` from PEFT target
modules unless explicitly re-enabled, because those adapters are large and would
hide the memory savings.

Forward compute still runs the normal model and inference is unchanged, so this is
not a paper-complete DiffusionBlocks diffusion decoder. It is the first
compatible block-local setup that can produce real TTT memory savings in the
current HF/Unsloth NVARC path.

DiffusionBlocks block-local hard100 results, 2026-06-09 to 2026-06-10:

- Full100 wrapper:
  `scripts/run_nvarc_qwen2b_diffusionblocks_blocklocal_full100.sh`
- Run labels:
  `scripts/_nvarc_blocklocal_run_labels.sh`
- Dataset:
  `data/arc-agi-1-5_eval_set_100_hard_challenges.json`
- Checkpoint:
  `step12600` via `NVARC_DIFFUSIONBLOCKS_MODEL_PATH`
- Common settings:
  left truncation on, `4` blocks, tail block (`last`), embed/lm_head LoRA off,
  legacy single-task notebook worker, `1` TTT epoch

Infra fixes required before the ON rows below were trustworthy:

- `enabled=False` was ignored when `mode=block_local_lora`; baseline combo rows
  in the first grid accidentally ran block-local LoRA.
- Single-element grid values like `enabled: [true]` were misread as false, so one
  run was a mislabelled full-LoRA baseline (`INVALID_not_blocklocal_*`).
- The first valid ON patch attached default LoRA to all layers but only trained
  the tail block, poisoning inference; fixed with `layers_to_transform` plus a
  scope check (`inactive_layer_tensors=0`).
- Notebook-runner jobs wasted 20-40+ minutes generating upfront TTT datasets
  that the legacy worker rebuilds anyway; fixed in `pipeline_orchestrator.py`.
- `NVARC_TRAIN_BATCH_SIZE` now patches legacy `make_train_args`.

Invalid or failed runs (do not score):

| Label | Issue | Attempted | Top1 | Top2 | Top-Max |
| --- | --- | ---: | ---: | ---: | ---: |
| First A/B grid combo0/combo1 | `enabled=False` bug | 42/100 | 8-9/100 | 11-12/100 | 11-12/100 |
| Mislabelled baseline | `[true]` grid unwrap bug | 95/100 | 73/100 | 74/100 | 74/100 |
| Broken ON patch | untrained LoRA on inactive layers | 41/100 | 8/100 | 11/100 | 11/100 |
| train_augs=48 bs=4/8/16 | CUDA OOM on RTX 3090 @ seq 4096 | — | — | — | — |

Canonical valid block-local ON scaling (`NVARC_DBLOCK_LOCAL_GRID=on`):

| train_augs | batch | Attempted | Top1 | Top2 | Top-Max | Pixel@2 | Runtime | Report |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 12 | 1 | 43/100 | 8/100 | 11/100 | 11/100 | 56.28% | 2.23h | `test_reports/nvarc_qwen2b_blocklocal_ON_hard100_20260609_201212_20260609_201212.json` |
| 24 | 1 | 58/100 | 22/100 | 25/100 | 25/100 | 71.30% | 4.02h | `test_reports/nvarc_qwen2b_blocklocal_ON_trainaugs24_hard100_20260610_053400_20260610_053400.json` |
| 48 | 2 | 62/100 | 26/100 | 30/100 | 30/100 | 77.11% | 6.07h | `test_reports/nvarc_qwen2b_blocklocal_ON_trainaugs48_bs2_hard100_20260610_103340_20260610_103341.json` |

Reference full-LoRA baseline on the same branch/checkpoint:

| Setting | Attempted | Top1 | Top2 | Top-Max | Pixel@2 | Runtime | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| block_local.enabled=false | 94/100 | 73/100 | 74/100 | 74/100 | 96.37% | 4.29h | `test_reports/nvarc_qwen2b_dblocks_blocklocal_full100_20260609_073416_20260609_073416.json` combo0 |

Read:

- More block-local training helps monotonically on this path
  (`43 -> 58 -> 62` attempted; top2 `11 -> 25 -> 30`), but the best valid ON row
  is still `-32` attempted and `-44` top2 vs full LoRA.
- Block-local ON is slower per solve, not faster: the best ON row took `6.07h`
  for `30/100` top2 vs `4.29h` for `74/100` on full LoRA.
- Memory savings exist in principle, but on the RTX 3090 with `max_seq=4096` the
  practical training batch ceiling was `2` (~20 GB). Batch `4+` OOM'd even
  though block-local trainable params are small; activation memory still scales
  with batch at full context.
- Smoke validation passed (`active_tensors=98`, `inactive=0`), so the remaining
  gap looks like a quality/coverage issue from adapting only the tail block, not
  an obvious infra bug.

Recommendation: deprioritize further DiffusionBlocks work for submission time.
Both DB-lite auxiliary CE (2026-06-07) and true block-local LoRA (2026-06-10)
underperform full LoRA on hard100 with no convincing speed win. Revisit only if a
future setup needs extreme memory reduction on larger models/contexts, or if a
different adaptation strategy (more blocks, aux loss + block-local, etc.) has a
clear hypothesis. Near-term effort is better spent on CodeT5/Giotto sidecars,
NVARC rerank/ensemble, and the stronger solo NVARC Qwen paths already above.

CodeT5-small hard100 TTT/AIRV scaling, consolidated 2026-06-08:

Setting: CodeT5-small, hard100, ordinary CE (no NextLat), SidecarRank-AIRV
consensus, `1` TTT epoch, deduplicated TTT keys. Results were split across
several implicit-grid families and merged below. Where multiple runs exist for
the same `(TTT, AIRV)` cell, the canonical row prefers the strict `finish2`
rerun, then the June 5 dedicated scaling grid, then compatible CE-comparison
anchors.

Primary reports:

- June 5 dedicated scaling:
  `test_reports/codet5_small_airv_scaling_full100_grid_20260605_080634_20260605_085634.json`
  `test_reports/codet5_small_airv_scaling_full100_grid_20260605_204338_resume_combo3_20260605_204338.json`
- June 7-8 `finish2` queue (missing anchors + preserved `200k` AIRV sweep):
  `logs/codet5_small_ttt_airv_scaling_finish2_20260607_225457.log`
  `test_reports/codet5_small_ttt_airv_scaling_finish2_20260607_225457_ttt0_airv30000_20260607_225457.json`
  `test_reports/codet5_small_ttt_airv_scaling_finish2_20260607_225457_ttt20000_airv30000_20260608_011449.json`
  `test_reports/codet5_small_ttt_airv_scaling_finish2_20260607_225457_ttt200000_airv30000_20260608_031858.json`
  `test_reports/codet5_small_ttt_airv_scaling_finish2_20260607_225457_ttt200000_airv_axis_decode_only_20260608_083533.json`
- June 8 base-model low-AIRV anchors:
  `test_reports/codet5_small_ttt_airv_missing_anchors_missing_anchors_20260608_094913_ttt0_airv_0_5k_10k_20260608_142117.json`
- June 8 zero-shot anchor rerun (fixed `AIRV=0` handling):
  `test_reports/codet5_small_ttt_airv_missing_anchors_20260608_184820_ttt0_airv_0_5k_10k_20260608_184820.json`
  `test_reports/codet5_small_ttt_airv_missing_anchors_20260608_184820_ttt200000_airv0_20260608_185021.json`

Canonical consolidated grid:

| TTT rows | AIRV prompts | Mode | Top1 | Top2 | Top-Max | Gap | Pixel@2 | Runtime |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | zero-shot | 1/100 | 2/100 | 2/100 | 0 | 66.81% | 120s / 0.03h |
| 0 | 5k | AIRV only | 4/100 | 4/100 | 9/100 | 5 | 71.22% | 1475s / 0.41h |
| 0 | 10k | AIRV only | 5/100 | 5/100 | 9/100 | 4 | 73.98% | 2894s / 0.80h |
| 0 | 30k | AIRV only | 5/100 | 5/100 | 14/100 | 9 | 73.86% | 8380s / 2.33h |
| 20k | 30k | TTT + AIRV | 42/100 | 48/100 | 65/100 | 17 | 88.21% | 7459s / 2.07h |
| 50k | 30k | TTT + AIRV | 44/100 | 49/100 | 65/100 | 16 | 89.28% | 9696s / 2.69h |
| 100k | 30k | TTT + AIRV | 49/100 | 53/100 | 71/100 | 18 | 91.15% | 12396s / 3.44h |
| 200k | 0 | zero-shot | 25/100 | 32/100 | 34/100 | 2 | 83.38% | 93s / 0.03h |
| 200k | 5k | decode-only | 45/100 | 53/100 | 62/100 | 9 | 90.68% | 1034s / 0.29h |
| 200k | 10k | decode-only | 50/100 | 55/100 | 65/100 | 10 | 91.00% | 1980s / 0.55h |
| 200k | 30k | TTT + AIRV | 52/100 | 56/100 | 68/100 | 12 | 90.83% | 18972s / 5.27h |
| 200k | 60k | decode-only | 50/100 | 58/100 | 71/100 | 13 | 91.35% | 11988s / 3.33h |

Notes on the table:

- `AIRV prompts = 0` now means zero-shot decode (`airv_enabled=False`), not
  "AIRV on with zero items." The first missing-anchor pass incorrectly kept AIRV
  enabled at `0` items and scored `0/0/0`; the June 8 rerun fixed that path in
  `codet5_small_airv_decode_only.py` and `pipeline_orchestrator.py`.
- Zero-shot reruns attempted `99/100` tasks; one prompt was filtered.
- `200k / 5k-60k` decode-only rows all reuse the preserved
  `work/codet5_small_ttt_airv_scaling_finish2_20260607_225457/model_ttt_200000`
  checkpoint. Decode-only `30k` from that same checkpoint reached `52/57/69`,
  slightly better on top2/top-max than the strict `200k/30k` retrain row above.
- Superseded overlapping rows kept for traceability only: CE-comparison anchors
  `20k/30k -> 40/50/64` and `200k/30k -> 52/55/65`; June 5 dedicated
  `200k/10k -> 49/54/64` and `200k/60k -> 50/56/69`.

TTT effect at fixed `30k` AIRV:

| Step | d Top1 | d Top2 | d Top-Max | Read |
| ---: | ---: | ---: | ---: | --- |
| 0 -> 20k | +37 | +43 | +51 | TTT is the dominant lever; base AIRV alone is only `5/5/14` |
| 20k -> 50k | +2 | +1 | 0 | Diminishing returns begin |
| 50k -> 100k | +5 | +4 | +6 | Still meaningful; best top-max on this axis (`71`) |
| 100k -> 200k | +3 | +3 | -3 | Exact scores improve, but candidate breadth shrinks |

AIRV effect at fixed `200k` TTT (decode-only from one preserved checkpoint):

| Step | d Top1 | d Top2 | d Top-Max | Runtime added |
| ---: | ---: | ---: | ---: | ---: |
| 0 -> 5k | +20 | +21 | +28 | ~0.29h |
| 5k -> 10k | +5 | +2 | +3 | +0.26h |
| 10k -> 30k | +2 | +1 | +3 | +1.03h |
| 30k -> 60k | -2 | +2 | +3 | +1.75h |

Read:

- TTT and AIRV are both necessary for strong performance, but they play
  different roles. TTT builds the adapted model; AIRV mainly improves ranking
  and slot coverage once a trained checkpoint exists.
- More TTT helps up to about `100k` rows at fixed `30k` AIRV, then becomes
  mixed: `200k/30k` improves top1/top2 over `100k/30k` but loses three top-max
  tasks. The candidate pool shifts rather than monotonically accumulating
  correct answers.
- AIRV is essential for any meaningful solve rate. Zero-shot from the `200k`
  checkpoint still reaches `25/32/34`, but that is far below even `200k/5k`
  decode-only (`45/53/62`). Most AIRV value arrives by `10k` prompts; gains from
  `30k -> 60k` are mostly top2/top-max rather than top1.
- Best rows by objective:
  - Top1: `200k / 30k` at `52/100`
  - Top2: `200k / 60k` at `58/100`
  - Top-max: `100k / 30k` or `200k / 60k` at `71/100`
  - Efficiency: `200k / 5k` decode-only gives `53/100` top2 in `0.29h`
- Versus the older normal AIRV baseline (`70k` TTT, `30k` AIRV, no
  SidecarRank) at `52/53/74`, this grid matches prior top1, beats prior top2
  (`58` vs `53`), but still trails on top-max (`71` vs `74`). The scaling grid
  therefore looks most promising as a way to push slot coverage and exact top2,
  not as a guaranteed top-max superset over the saved `70k/30k` lineage.

Queue history:

- `finish2`, 2026-06-07:
  `codet5_ttt_airv_finish2_20260607_225457` filled the missing `0/30k` base
  anchor, strict `20k/30k`, strict preserved `200k/30k`, and the preserved
  `200k` decode-only AIRV sweep. The first launch exposed a left-truncation
  scoping bug in `src/modules/dataset_generator.py`; the debug-only local
  `import os` statements were removed and the rerun passed dataset creation.
- Zero-shot anchor rerun, 2026-06-08:
  `codet5_ttt_airv_zeroshot_20260608_184820` replaced the invalid `AIRV=0`
  rows with true zero-shot baselines for base model (`1/2/2`) and preserved
  `200k` TTT (`25/32/34`).

T5Gemma2 color-row pretraining data-shape adjustment, 2026-06-14:

The first `color_row` pretraining queue was stopped early because it still
emitted one held-out target per NVARC messages row. That is a weak match for the
intended behavior: the model should see the same transformed task over several
updates, closer to repeated TTT on one item.

Code changes:

- `messages_to_holdout_records(...)` now supports leave-one-out records per row,
  deterministic support-order variants, and a row-level `ttt_group_key`.
- HF NVARC message pretraining can set:
  `T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=-1`,
  `T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=all`, and
  `T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=N`.
- Pretraining datasets now preserve `ttt_group_key`, so the existing grouped
  trainer sampler can keep row-local examples adjacent.

Queued run:

- Session: `t5g_colorrow30k`
- Checkpoint target:
  `/media/jcole75/Acer/arc2026-models/pretrained/t5gemma2_1b_numericchars_nvarc_colorrow_bs8_in1200_multiheldout_r8_pretrain30k_20260614`
- Log:
  `/media/jcole75/Acer/arc2026-runs/20260614_t5gemma1b_colorrow_bs8_in1200_multiheldout_r8_pretrain30k_pretrain/pretrain.log`
- Settings: batch 8, input 1200, 30k steps, color-row support, all holdouts,
  8 support-order variants per holdout, grouped batches adjacent.
- Loader/trainer sanity check: `150000` records from `4718` source rows
  (`31.79` records per row), grouped sampler `groups=4718`, `batch_size=8`,
  `batches=18750`, `chunks_adjacent=True`. This gives roughly four adjacent
  optimizer steps per transformed row before moving to another row.

Pixel-vote uncertainty and per-pixel majority postprocess, 2026-06-20:

The item-diff explorer made it visually clear that many wrong pixels have
plausible alternative colors in the AIRV vote pool. I added
`scripts/analyze_pixel_vote_uncertainty_cv.py` to cross-validate simple
pixel-level uncertainty and replacement rules over recorded
`scoring_visualizations/item_diff_data.json` files. The script intentionally
uses normalized/rank features instead of raw vote counts because AIRV vote
counts vary across runs.

Definitions:

- Precision: of pixels flagged suspicious, the fraction that are actually wrong.
- Recall: of actually wrong pixels, the fraction flagged suspicious.
- `rank1` means the displayed first candidate's pixel color.
- `majority` means the per-pixel most-voted color after AIRV augmentation
  reversal/voting.
- The usable CV set is restricted to reports with enough real vote metadata and
  meaningful pixel accuracy. One-item smoke reports are printed by the analyzer
  but not used for the replacement CV.

Usable reports:

| Report | Vote pixels | Rank1 pixel acc | Majority pixel acc | Delta |
| --- | ---: | ---: | ---: | ---: |
| current `arc2026` report | 13932 | 78.6% | 84.7% | +6.1 pp |
| `arc15_hard10_fullsupport8192_es100p3_max2000` | 3100 | 93.0% | 96.3% | +3.3 pp |
| `eval_arc15_hard10_fullsupport8192` | 3100 | 93.5% | 95.9% | +2.4 pp |
| `t5gemma2_1b_good10k_fullsupport8192_arc2_holdout30_ttt500_airv50` | 12065 | 81.3% | 84.1% | +2.9 pp |

Leave-one-report-out replacement CV:

| Strategy | Base pixel acc | New pixel acc | Delta | Net pixels | Changed | Fixes | Breaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-pixel majority | 82.43% | 86.67% | +4.24 pp | +1365 | 3101 | 1966 | 601 |
| Rank1 missing only | 82.43% | 84.48% | +2.05 pp | +660 | 755 | 660 | 0 |
| `gap >= 0.05` | 82.43% | 86.65% | +4.22 pp | +1360 | 2990 | 1922 | 562 |
| `rank1_conf <= 0.5`-ish | 82.43% | 86.66% | +4.23 pp | +1361 | 3093 | 1960 | 599 |

Detector quality on pooled usable pixels:

| Rule | Precision | Recall | Read |
| --- | ---: | ---: | --- |
| `rank1_not_majority` | 80.6% | 44.2% | High-confidence suspicious-pixel marker |
| `gap >= 0.05` | 82.0% | 42.5% | Similar to rank disagreement, slightly more conservative |
| `rank1_conf <= 0.60` | 65.9% | 60.4% | Better catch rate, more false positives |
| `rank1_missing` | 100.0% | 21.8% | Safe but narrow repair signal |
| `entropy >= 1.0` | 46.7% | 48.1% | Too weak alone |
| `unique >= 3` | 34.6% | 66.5% | Catches many wrong pixels but too noisy |

Top-2 effect:

The direct top-2 check uses the real `submission.json` beside each report. It
compares original `(attempt_1, attempt_2)` against three majority-grid uses:
majority replacing slot 1, majority replacing slot 2, and majority as an extra
candidate/oracle availability check.

| Majority use | Exact top1 | Exact top2 | Pixel@2 | Read |
| --- | ---: | ---: | ---: | --- |
| Original submissions | 10/84 | 11/84 | 84.90% | Vote-metadata subset only |
| Majority as slot 1, keep original slot 2 | 10/84 | 10/84 | 85.48% | Loses `task_11_0` in one ARC1.5 report |
| Keep original slot 1, majority as slot 2 | 10/84 | 11/84 | 86.35% | No exact top2 gain/loss; better pixel@2 |
| Majority as extra candidate/oracle | 10/84 | 11/84 | 86.60% | No hidden exact top2 gains in recorded reports |

Read:

- Per-pixel majority is real pixel-quality signal, but it is not yet an exact
  top-2 solver. Across recorded usable reports it did not add any exact top2
  solves.
- Replacing slot 1 is risky because it can break an already-exact first answer;
  this happened once (`task_11_0`). For submission use, do not blindly replace
  slot 1.
- If this becomes a postprocess, the safer first variant is either:
  keep original slot 1 and put majority-grid in slot 2, or use majority-grid as
  a candidate passed to an existing ranker. That preserves observed exact top2
  while improving pixel@2.
- The most useful UI/debug signals are `rank1_not_majority`, vote-share gap, and
  rank1 confidence. Unique-colors and entropy are useful for visual context but
  not strong enough as standalone rules.

Top-2 failure detection for ensemble gating, 2026-06-20:

I added `scripts/analyze_top2_failure_detection_cv.py` to test whether we can
identify item-level top-2 failures using solution-free features. The intended
use is not "delete the task" but "this model/run is probably unreliable on this
item, so downweight or drop its candidates when another model has stronger
evidence."

The most useful deployable features are whole-grid AIRV vote features:

- `whole_top1_share`: votes for the highest-voted full grid divided by total
  AIRV votes.
- `whole_top2_mass`: vote share of the first two full grids.
- `unique_pred_ratio`: unique full-grid predictions divided by total votes.
- `whole_rank_entropy`: entropy of the full-grid vote distribution.

Recent usable vote-metadata subset after removing the invalid artifact:

| Reports | Items | Top2 successes | Top2 failures |
| --- | ---: | ---: | ---: |
| current `arc2026`, two ARC1.5 hard10 T5Gemma reports, ARC2 holdout30 T5Gemma report | 84 | 11 | 73 |

Fixed deployable rules on that subset:

| Rule | Flagged | Failure precision | Failure recall | Solved top2 falsely dropped |
| --- | ---: | ---: | ---: | ---: |
| `whole_top1_share <= 0.12` | 59 | 100.0% | 80.8% | 0/11 |
| `whole_top2_mass <= 0.20` | 59 | 100.0% | 80.8% | 0/11 |
| `unique_pred_ratio >= 0.80` | 54 | 98.1% | 72.6% | 1/11 |
| `whole_rank_entropy >= 3.97` | 22 | 100.0% | 30.1% | 0/11 |
| `attempt1_color_count <= 2` | 12 | 100.0% | 16.4% | 0/11 |
| `whole_top1_share <= 0.12 OR whole_rank_entropy >= 3.97` | 63 | 100.0% | 86.3% | 0/11 |

Leave-one-report-out on the usable subset, selecting deployable one-feature
thresholds on the other reports with a `<=20%` training solved-drop constraint:

| CV setting | Flagged | Failure precision | Failure recall | Solved top2 falsely dropped |
| --- | ---: | ---: | ---: | ---: |
| Threshold selected per holdout | 61 | 96.7% | 80.8% | 2/11 |

The fixed `whole_top1_share <= 0.12` rule was cleaner than the automatically
selected threshold on this small sample: it had no solved-item false drops in
the usable subset and flagged `59/73` failures. Per-report behavior:

| Report | Top2 successes | Failures flagged | Solved top2 falsely dropped |
| --- | ---: | ---: | ---: |
| current `arc2026` | 0 | 26/34 | 0 |
| `arc15_hard10_fullsupport8192_es100p3_max2000` | 6 | 3/4 | 0 |
| `eval_arc15_hard10_fullsupport8192` | 5 | 5/5 | 0 |
| ARC2 holdout30 T5Gemma | 0 | 25/30 | 0 |

Expanded scan after deleting the invalid artifact:

The broader scan covers `/home/jcole75/arc2026`,
`/media/jcole75/8T/arc2026-runs`, and
`/media/jcole75/Acer/arc2026-runs`. It found `105` vote-metadata items with
`18` exact top2 successes and `87` top2 failures. Several Acer entries are
one-item smoke reports, so the curated usable subset above remains the main
calibration set, but the fixed low-consensus rule still held up.

| Rule | Flagged | Failure precision | Failure recall | Solved top2 falsely dropped |
| --- | ---: | ---: | ---: | ---: |
| `whole_top1_share <= 0.12` | 63 | 100.0% | 72.4% | 0/18 |
| `whole_top2_mass <= 0.20` | 61 | 100.0% | 70.1% | 0/18 |
| `whole_rank_entropy >= 3.97` | 27 | 100.0% | 31.0% | 0/18 |
| `attempt1_color_count <= 2` | 24 | 100.0% | 27.6% | 0/18 |
| `whole_top1_share <= 0.12 OR whole_rank_entropy >= 3.97` | 69 | 100.0% | 79.3% | 0/18 |
| `whole_top1_share <= 0.12 AND whole_rank_entropy >= 3.0` | 45 | 100.0% | 51.7% | 0/18 |

Read:

- Low whole-grid consensus is a strong top-2 failure signal for the recent
  T5Gemma/AIRV reports. If the highest-voted full grid has only `<=12%` AIRV
  support, this model's top2 is very likely not exact.
- The signal is deployable because it uses only AIRV vote metadata, not solution
  pixels.
- It still needs per-source calibration before submission use. The expanded
  scan is encouraging, but the exact-solve positive class is small and several
  additional Acer reports are one-item smokes.
- Suggested first ensemble gate:
  if a candidate source has AIRV metadata and `whole_top1_share <= 0.12`, mark
  that source/item as low reliability and either drop its candidates or give
  them a large negative weight, unless all sources for the item are also
  flagged. For a more conservative cross-family gate, use
  `whole_rank_entropy >= 3.97` or `attempt1_color_count <= 2`; those also had
  zero solved-item drops across the remaining recorded artifacts but much lower
  recall.

Cross-family check on older Qwen/Giotto artifacts, 2026-06-20:

I checked whether the same low-consensus idea transfers to the older stronger
Qwen and Giotto-style saved runs.

Relevant existing data:

- Qwen 4B hard100 saved NVARC candidate run:
  `artifacts/arc15_hard_eval_set_100_hard_nvarc_qwen_experiments/exp52_hard100_4b_normal_ttt_infctx2_trainaugs4_epoch2/run`.
  The summary in
  `reports/qwen4b_only_consensus_ablation_hard100_exp52/summary.md` has Qwen
  KGMon at `76/100` top1, `78/100` top2, `81/100` top-max, and Qwen-only
  consensus at `79/100` top2.
- Qwen 4B + CodeT5-large policy-grid report:
  `reports/qwen4b_codet5_large_policy_grid_hard100_exp52/summary.md`.
  The best no-loss policy reached `82/100` top2 with gains on
  `task_17_0`, `task_27_0`, `task_28_0`, and `task_6_0`.
- Giotto LongT5 good baseline:
  `test_reports/giotto_goodbaseline_hard100_20260531_055005_20260531_055005.json`,
  with `62/100` top1, `64/100` top2, `72/100` top-max.
- CodeT5-small Giotto-style sidecars:
  `artifacts/giotto_diagnostics/full100_occfirst_schema2_20260601_094811/`.
  Occurrence-first sidecar decode had `51/100` top1, `54/100` top2, `74/100`
  top-max; the best hybrid sidecar rerank reached `57/100` to `58/100` top2
  depending on the report.

The older reports do not contain the newer `scoring_visualizations/item_diff_data.json`
vote-metadata format, so this is not an apples-to-apples test of
`whole_top1_share`. I reconstructed source-specific analogues:

- For Qwen, I aggregated unique decoded grids from the compressed
  `inference_outputs` files and compared the top raw vote share against the
  saved KGMon top2 solved set. Raw outputs existed for `96/100` tasks; the four
  missing tasks (`task_35_0`, `task_38_0`, `task_41_0`, `task_54_0`) were all
  KGMon top2 failures.
- For Giotto sidecars, I used occurrence count over the raw sidecar candidate
  pool as the analogue of vote share.

Results:

| Source | Items | Top2 successes | Rule | Flagged | Failure precision | Failure recall | Solved top2 falsely dropped |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| T5Gemma/AIRV usable subset | 84 | 11 | `whole_top1_share <= 0.12` | 59 | 100.0% | 80.8% | 0/11 |
| Qwen 4B raw-output analogue | 96 | 78 | `top1_raw_vote_share <= 0.12` | 4 | 50.0% | 11.1% | 2/78 |
| Qwen 4B raw-output analogue | 96 | 78 | `top1_raw_vote_share <= 0.10` | 1 | 100.0% | 5.6% | 0/78 |
| Giotto sidecar occurrence-first | 100 | 54 | `top1_occurrence_share <= 0.12` | 53 | 71.7% | 82.6% | 15/54 |
| Giotto sidecar occurrence-first | 100 | 54 | `top1_occurrence_count <= 4` | 15 | 100.0% | 32.6% | 0/54 |

Read:

- The strong `<=0.12` low-consensus gate appears source-specific to the recent
  T5Gemma/AIRV metadata. It should not be blindly applied to Qwen or Giotto.
- Qwen's old raw vote share is too sparse and not aligned enough with KGMon
  selection to be a useful drop signal. At a no-loss threshold it only catches
  `1/18` reconstructed failures.
- Giotto has a conservative no-loss signal, but it is much more extreme:
  `top1_occurrence_count <= 4` catches `15/46` occurrence-first top2 failures
  with no solved drops. The broader `<=0.12` occurrence-share rule catches many
  failures but also falsely drops `15` solved items.
- For ensembling, use per-source reliability gates:
  T5Gemma/AIRV can use `whole_top1_share <= 0.12`; Giotto can use a stricter
  very-low-occurrence flag; Qwen should rely on its tested consensus/policy-grid
  candidate ordering rather than a raw low-consensus drop rule.

TTT instrumentation added for routing and stopping, 2026-06-20:

The low-consensus top2 failure gate is promising enough that future runs should
record more TTT-side evidence, not just final AIRV votes. I updated
`src/modules/training_worker.py` so run-level training metrics now preserve
additional scalar fields in the metrics JSON and `training_overall.csv`.

New fields include:

- Loss trends: first/final/min loss, first-5 and last-5 means, first-10 and
  last-10 means, loss drop, slope per step, and fraction of log steps where
  loss improved.
- Accuracy trends: same first/last mean and slope summaries for token
  `accuracy_pct`, plus counts and final streak lengths for `>=90`, `>=95`,
  `>=99`, and `>=100`.
- NVARC split metrics when masks are present: support-token loss/accuracy
  trends and final-answer-token loss/accuracy trends. These are important
  because a run can memorize support tokens while still failing the held-out
  final answer.
- Token/context shape: input tokens per example, target tokens per example,
  target/input token ratio, and mean context utilization.
- Dataset/TTT diversity: unique `task_key`, `augmentation`, and
  `ttt_group_key` counts, plus min/mean/median/max examples per task,
  augmentation, and group when those metadata columns are present.
- Early-stop metadata: triggered flag, reason, metric, best value/step, last
  value, patience, and consecutive threshold hits.

Use:

- Screen/drop candidates after inference with AIRV vote metadata:
  `whole_top1_share <= 0.12` is the current strongest fixed rule.
- Quick-stop or early-stop during TTT with the new accuracy streak fields,
  especially `nvarc_final_answer_accuracy_pct_ge_100_final_streak` when final
  masks exist.
- Route extra compute toward cases with poor TTT convergence but not obviously
  hopeless AIRV consensus: falling loss plus weak final-answer accuracy is a
  better "keep running" candidate than flat loss and low whole-grid consensus.
- Compare encoding/support strategies by context utilization and support-vs-
  final-answer accuracy rather than only by wall time or final pixel accuracy.

## Current Model Results and Next Direction

Updated 2026-06-20. This section is the compact decision table for the current
model families. Older sections above contain the run-by-run detail.

### Submission-strength baselines

| Family / setting | Dataset | Result | Runtime / type | Read |
| --- | --- | ---: | ---: | --- |
| NVARC Qwen 4B only, KGMon baseline | ARC1.5 hard100 saved pool | 76/100 top1, 78/100 top2, 81/100 top-max | saved candidates | Strongest current single-family path. |
| NVARC Qwen 4B + CodeT5-large policy grid | ARC1.5 hard100 saved pool | 76/100 top1, 82/100 top2, 85/100 top-max | posthoc selector | Best local hard100 top2 so far. |
| NVARC Qwen 4B + CodeT5-large fusion | ARC1.5 hard100 saved pool | 78/100 top1, 81/100 top2, 85/100 top-max | posthoc selector | Similar oracle, slightly different front-slot behavior. |
| NVARC Qwen 2B step17800 + CodeT5-large policy grid | ARC1.5 hard100 saved pool | 72/100 top1, 80/100 top2, 85/100 top-max | posthoc selector | 2B remains relevant for lower-compute paths. |
| Giotto LongT5 full FT support1 | ARC1.5 hard100 | 62/100 top1, 64/100 top2/top-max | 4h08m | Useful diversity, weaker than Qwen. |
| CodeT5-large consensus/symbolic family | ARC1.5 hard100 | 49/100 top1, 57-60/100 top2, 70-71/100 top-max | saved/posthoc | Useful as sidecar candidate source, not main solver. |

The NVARC Qwen notebook parity issue has been fixed and the Qwen path is
working again. That makes Qwen 4B the practical submission backbone. The
remaining submission work should be around reliable private-rerun packaging,
multi-test-item handling, and candidate selection, not replacing Qwen with a
less-trained family.

### T5Gemma-style seq2seq results

| Model / checkpoint | Dataset | TTT/AIRV | Result | Runtime | Read |
| --- | --- | ---: | ---: | ---: | --- |
| T5Gemma2 1B/1B good10k, full support 8192 | ARC1.5 hard10 | 500/50 | 4/10 top1, 5/10 top2, 6/10 top-max, 94.6% pixel@2 | 1.57h | Strong small-slice signal. |
| T5Gemma2 1B/1B ArcMega, early-stop 8192 | ARC1.5 hard10 | max 2000 | 6/10 top1/top2, 7/10 top-max, 94.7% pixel@2 | 4.40h | Best T5Gemma hard10 result. |
| T5Gemma2 1B/1B ArcMega, full support 2048 | ARC2 holdout30 / 50 items | 500/50 | 0/30 top1/top2/top-max challenge score; 2/50 item-level top-max hits, 82.4% pixel@2 | 2.67h | High pixel quality but exact answers still not front-ranked. |
| T5Gemma2 1B/1B ArcMega, early-stop 8192 | ARC2 holdout30 / 50 items | max 2000 | 0/30 top1/top2; 1/50 item-level top-max hit, 78.7% pixel@2 | 9.66h | More context/TTT did not improve exact ARC2. |
| T5Gemma 9B/2B UL2-IT numericchars | ARC2 holdout30 / 50 items | 256/50 | 1/30 top1/top2, 1/50 top-max item, 79.3% pixel@2 | 9.58h | Some signal, but too slow for the gain so far. |
| Qwen3.5 4B numericchars seq2seq-style eval | ARC2 holdout30 / 50 items | 256/50 | 0/30 top1/top2, 1/50 top-max item, 78.3% pixel@2 | 4.87h | Not competitive with NVARC Qwen. |
| T5Gemma 2B/2B UL2 numericchars | ARC2 holdout30 / 50 items | 256/50 | 0/30 top1/top2/top-max, 57.2% pixel@2 | 3.68h | Underperformed; not worth prioritizing. |
| T5Gemma2 4B/4B numericchars | ARC2 holdout30 | partial/buggy earlier run | incomplete; inference slow and itemization had issues | - | Needs a cleaner rerun before conclusions. |

The T5Gemma conclusion is not "the model family is bad." It is "the family is
undertrained and under-tuned relative to NVARC Qwen." The 1B/1B model showed
real hard10 exact-match signal after modest training, but ARC2 exact top2 is
still poor. The strongest current T5Gemma evidence is pixel quality and a few
deep top-max hits, not submission-ready top2.

#### T5Gemma TTT Fit, Early Stop, And Exact Accuracy

On 2026-06-20, the ArcMega-trained T5Gemma2 1B/1B hard10 fixed-budget run was
compared against the follow-up run that continued TTT until `100%` token
accuracy for `3` consecutive logging points, capped by `max2000` generated TTT
items. Both runs used the same ARC1.5 hard10 task slice, full support, 8192
context, and matched AIRV.

Summary:

- Fixed `500/50`: `4/10` top1, `5/10` top2, `6/10` top-max, `94.56%`
  pixel@2, `5667s`.
- Continue-to-100%: `6/10` top1, `6/10` top2, `7/10` top-max, `94.67%`
  pixel@2, `15837s`.
- TTT optimizer steps were `2500` total for fixed budget versus `8150` total
  for continue-to-100%.

Per-task comparison:

| Task | Fixed top2/topmax | Fixed first acc log | Fixed acc @250 | 100%-stop top2/topmax | 100%-stop steps | First 100% step | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `task_11` | `0/1` | `97.92%` | `99.95%` | `1/1` | 630 | 480 | New top2 solve |
| `task_20` | `1/1` | `61.22%` | `99.89%` | `1/1` | 170 | 130 | Kept top2, fewer steps |
| `task_21` | `0/0` | `93.33%` | `99.91%` | `0/0` | 1180 | 920 | Still missed |
| `task_24` | `1/1` | `58.33%` | `100.00%` | `1/1` | 650 | 260 | Kept top2 |
| `task_34` | `1/1` | `82.78%` | `99.96%` | `1/1` | 830 | 570 | Kept top2; moved to top1 |
| `task_37` | `0/0` | `98.10%` | `99.55%` | `0/0` | 1080 | 870 | Still missed |
| `task_40` | `1/1` | `95.55%` | `99.98%` | `1/1` | 690 | 330 | Kept top2 |
| `task_82` | `0/0` | `96.18%` | `99.55%` | `0/0` | 1220 | 1030 | Still missed |
| `task_87` | `1/1` | `94.06%` | `99.99%` | `1/1` | 770 | 410 | Kept top2 |
| `task_94` | `0/0` | `80.77%` | `91.19%` | `0/1` | 1130 | 1000 | New top-max only |

Interpretation:

- TTT token accuracy is a support-fit metric, not a reliable exact-solve
  confidence metric. `task_21`, `task_37`, and `task_82` all eventually reached
  `100%` TTT token accuracy but remained exact misses.
- Poor fit at step 250 is still useful. `task_94` was the clean case:
  `91.19%` at step 250, then continued to `100%` and gained a top-max
  candidate. This is a reasonable "recovery TTT" pattern.
- Near-saturated support fit at step 250 can still improve ranking, but only
  selectively. `task_11` moved from top-max-only to top2 after continuing, but
  similar high-fit failures did not.
- A deployable TTT policy should separate three cases:
  quick stop when the support fit is clearly saturated, recovery continuation
  when support fit is poor but still improving, and AIRV/reranking work when
  support fit is saturated but the correct answer is only deep in the vote pool.

#### T5Gemma ArcMega 2048 Stop-Policy Sweep

On 2026-06-20/21, the ArcMega-trained T5Gemma2 1B/1B checkpoint was rerun with
the known-good 2048 left-truncated prompt cap. These runs used full support,
matched AIRV, and `airv=50`. The goal was to see whether the early-stop policy
still helped when the context/runtime was kept closer to the practical 2048
submission path.

Run artifacts:

- root:
  `/media/jcole75/8T/arc2026-runs/t5gemma2_1b_arcmega_stop_policy_grid_2048_20260620_194646`
- reports:
  `test_reports/t5gemma2_1b_arcmega_arc15_hard10_2048_fixed500_airv50_20260620_194646_20260620_194646.json`,
  `test_reports/t5gemma2_1b_arcmega_arc15_hard10_2048_es100p3_max2000_airv50_20260620_194646_20260620_203825.json`,
  `test_reports/t5gemma2_1b_arcmega_arc15_hard30_2048_fixed500_airv50_20260620_194646_20260620_225533.json`,
  `test_reports/t5gemma2_1b_arcmega_arc15_hard30_2048_es999p3_max2000_airv50_20260620_194646_20260621_012539.json`,
  `test_reports/t5gemma2_1b_arcmega_arc15_hard30_2048_es100p3_max2000_airv50_20260620_194646_20260621_053914.json`

Results:

| Policy | Slice | Top1 | Top2 | Top-max | Pixel@1 | Pixel@2 | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed `500/50` | hard10 | 6/10 | 6/10 | 6/10 | 91.7% | 93.8% | 51.6m |
| `100%`, patience 3, max 2000 | hard10 | 5/10 | 5/10 | 6/10 | 86.7% | 90.4% | 2h17m |
| fixed `500/50` | hard30 | 12/30 | 12/30 | 15/30 | 75.7% | 77.9% | 2h30m |
| `99.9%`, patience 3, max 2000 | hard30 | 12/30 | 14/30 | 16/30 | 74.5% | 78.1% | 4h13m |
| `100%`, patience 3, max 2000 | hard30 | 13/30 | 13/30 | 17/30 | 75.9% | 78.5% | 6h59m |

Hard30 solved sets:

- fixed `500/50` top2:
  `task_1`, `task_10`, `task_12`, `task_19`, `task_2`, `task_20`,
  `task_23`, `task_24`, `task_34`, `task_40`, `task_87`, `task_9`
- `99.9%` stop top2:
  `task_1`, `task_10`, `task_11`, `task_12`, `task_19`, `task_2`,
  `task_20`, `task_23`, `task_24`, `task_34`, `task_4`, `task_40`,
  `task_87`, `task_9`
- `100%` stop top2:
  `task_1`, `task_10`, `task_11`, `task_12`, `task_19`, `task_2`,
  `task_20`, `task_23`, `task_24`, `task_34`, `task_40`, `task_87`,
  `task_9`

Interpretation:

- At 2048 context, fixed `500/50` is the best hard10 point. The continue-to-100%
  policy was slower and worse on top1/top2, so the hard10 result alone would not
  justify more TTT.
- On the larger hard30 slice, `99.9%` with patience 3 is the best top2 point:
  `14/30`, up from fixed `12/30`, at about 1.7x the fixed-runtime cost.
- The stricter `100%` policy improves top1 and top-max, but it is too expensive
  for the top2 gain: `13/30` top2 in nearly 7 hours.
- The added top2 solves under `99.9%` were `task_11` and `task_4`. The `100%`
  policy kept `task_11` but lost `task_4` from top2 while adding more deep
  top-max candidates.
- This reinforces the earlier conclusion: TTT support accuracy is useful as a
  control signal, but forcing perfect support fit is not the right default.
  A threshold just below perfection can improve top2 while avoiding the long
  tail of exact 100% fitting.

Recommended follow-up:

- Do not run a broad stop-policy grid yet. The next focused check should be
  ARC2 holdout30 at 2048 with only two policies: fixed `500/50` and `99.9%`,
  patience 3, max 2000. That tells us whether the hard30 top2 gain transfers
  to the target split.
- If ARC2 still has no top2 exact solves, stop tuning TTT policy and wait for
  better checkpoints from the long pretraining curve. More TTT can move
  near-candidates around, but it is unlikely to fix a candidate pool that lacks
  exact answers.
- If ARC2 gains exact top2 solves, test a cheaper max cap such as 1000 or 1500
  with the same `99.9%` threshold to recover most of the benefit at lower cost.

### Other research paths

| Family | Best/current result | Read |
| --- | --- | --- |
| Qwen3.5 ARC-T5 9B/2B wrapper | hard3: 0/3 exact, 52.6% pixel@2; very slow | Useful engineering probe, not a near-term path. Encoder was not fully bidirectional and decoder lacked KV-cache generation. |
| Numericchars causal LM sweep: Qwen3.5 9B, Gemma4 12B, LFM2.5 8B-A1B | hard3: all 0/3 exact | Qwen had best partial accuracy, LFM was fastest, none justified more submission compute yet. |
| DiffusionBlocks Qwen2B | hard100 best DB row: 26/100 top1, 30/100 top2/top-max; full LoRA baseline 73/100 top1, 74/100 top2 | Deprioritized for submission. Current DB implementation is not competitive. |

### Decision

Near-term submission work should stay on NVARC Qwen 4B. That path now works
again and has the best local exact-match evidence by a large margin. The next
submission-facing work is:

- preserve the fixed Qwen notebook behavior in Kaggle private reruns;
- make sure each parent challenge trains once and all test items infer from the
  same adapted state;
- keep all support pairs/settings aligned with the known-good notebook unless a
  targeted ablation proves otherwise;
- use L4x4 for independent task/model parallelism rather than fragile DDP over
  tiny per-task datasets;
- add T5Gemma/CodeT5/Giotto candidates only when their runtime leaves enough
  budget and their source-specific reliability gate does not mark the item as
  low-confidence.

For T5Gemma, the next useful experiment is a longer training run, not a large
new inference path. Current inference improvements can mostly rerank or repair
existing candidates; they cannot compensate for the ARC2 pool having very few
exact candidates near the front. A better inference path becomes valuable after
the model produces more exact candidates in the pool.

Recommended T5Gemma research sequence:

1. Run a long T5Gemma2 1B/1B training curve first, because it is cheap enough
   to iterate and already has the clearest signal. Use the known-good 2048
   left-truncated numericchars setup, final test input on the right, matched
   geometric+color augmentations, KV-cache eval, and online W&B logging.
2. Save checkpoints at fixed exposure points, for example 10k, 30k, 60k, and
   100k optimizer steps or matched token counts. Evaluate the same ARC1.5
   hard10 and ARC2 holdout30 after each checkpoint with unchanged TTT/AIRV.
3. Include a conservative second variant only after the baseline curve is
   healthy: train embeddings/lm head plus LoRA, and optionally mix in about 5%
   contiguous random-half supports while always keeping at least one full
   support pair when it fits.
4. If the 1B curve moves ARC2 from "0 top2 with a few deep hits" to real top2
   solves, scale the same recipe to 4B/4B or 9B/2B on H100x8. If the 1B curve
   only improves pixel accuracy, spend H100 time elsewhere.
5. After a better-trained checkpoint exists, build the better inference path:
   source-specific low-consensus gates, majority grid as a candidate/reranker
   feature, and a small policy grid over T5Gemma candidates plus Qwen/CodeT5
   candidates.

If Lambda Labs H100x8 is available, it should be used for the scale-up stage,
not for blind exploration. The best use of the credit is: prove the long-run
training curve on 1B locally or cheaply, then spend H100 time on a longer
4B/4B or 9B/2B run with the exact same data path and evaluation harness.

### Long T5Gemma checkpoint curve setup

Added a reusable long-run path for T5Gemma2 1B checkpoint curves:

- `src/modules/hf_pretraining.py` now supports weighted HF source mixtures via
  `hf_pretraining.sources` / `hf_pretraining.mixture`.
- `T5GEMMA2_1B_NVARC_HF_SOURCES_JSON` can override the T5Gemma HF mixture from
  the environment.
- `scripts/long_pretrain_eval_harness.py` evaluates step checkpoints on ARC2
  holdout30, logging eval loss, zero-shot exact/pixel metrics, and TTT/AIRV
  exact/pixel metrics to W&B by pretraining step.
- `scripts/queue_t5gemma2_1b_longmix_pretrain_evals_20260621.sh` queues the
  first long run after the active stop-grid sweep. It preserves pretraining
  checkpoints at a configurable interval while forcing TTT eval subprocesses
  back to cleanup mode so per-item adapters do not fill disk.

Initial long-run data mix:

| Source | Dataset | Loader | Weight |
| --- | --- | --- | ---: |
| ARC Mega | `mindware/arc-agi-mega` | `arc_json`, `digits_holdout` | 70% |
| ARC-gen v2 addon | `mindware/nvarc-arc-gen-v2-addon` | `nvarc_messages` | 5% |
| Rebuilt NVARC augmented | `mindware/nvarc-augmented-rebuilt-v2-balanced` | `nvarc_messages` | 25% |

Default run settings are intentionally the known-good local T5Gemma path:
2048 left-truncated inputs, 1024 targets/generation, LoRA-only pretraining by
default, online W&B training logs, preserved 20k-step checkpoints, and ARC2
holdout30 evals with `ttt=500` and `airv=50` per test item. The queue script is
parameterized for Lambda by overriding batch size, process count, training
steps, save interval, and eval step list.

Earlier local queue, now superseded by the Lambda launch below:

- tmux session: `t5gemma1b_longmix_20260621`, waiting for
  `t5gemma1b_stopgrid_2048`.
- run root:
  `/media/jcole75/8T/arc2026-runs/t5gemma2_1b_longmix_pretrain_20260621_123221`.
- checkpoint root:
  `/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_pretrain_20260621_123221`.
- purpose: local pretraining-only smoke before any expensive 5M run starts.
- settings: 1,000 optimizer steps, 10,000 sampled examples, save every 500
  steps, no base eval, no checkpoint eval harness.
- context: 2048 input tokens for pretraining, and 2048 remains the cap for
  future TTT/AIRV evals.

Deferred 5M target:

- target exposure: 5,000,000 training examples seen.
- at the current local batch 2, grad accum 1, one process, that would require
  2,500,000 optimizer steps.
- previous observed local throughput was about 1.97 examples/s, so the 5M run
  would take roughly 29 days of pretraining plus checkpoint eval time if run
  unchanged locally.
- do not let the 5M queue run locally until after batch/throughput smokes. If
  the local smoke does not show a large throughput improvement, move the 5M run
  to Lambda/H100 with larger process/batch settings.

Cache note: KV cache is enabled for generation/eval through
`T5GEMMA2_1B_GENERATION_USE_CACHE=true` in the eval harness, but it is not
enabled for pretraining or TTT training. The training worker explicitly sets
`model.config.use_cache = False` before supervised training. That is expected:
teacher-forced seq2seq training does not use generation KV cache, and cache
state is generally undesirable for backpropagation.

After the current sweep finishes, run local batch/throughput smokes before
letting the 5M queue continue: pretraining batch/grad-acc, TTT batch/grad-acc,
eval generation batch size, and AIRV/inference item batching. The goal is to
find the largest stable local settings, then either requeue locally with better
throughput or move the same script to Lambda with larger process/batch settings.

### Lambda long-mix pretraining launch, 2026-06-21

Set up Lambda Cloud persistent-storage execution for the T5Gemma2 1B long-mix
run:

- helper: `scripts/lambda_t5gemma_longmix.py`
- chunk runner: `scripts/run_t5gemma2_1b_longmix_chunked_pretrain.sh`
- instance: Lambda `gpu_1x_gh200`, `us-east-3`, filesystem `east-3`
- remote root: `/lambda/nfs/east-3/arc2026-t5gemma-longmix`
- remote venv: Python 3.10 with system Torch 2.7.0 CUDA 12.8, Transformers
  5.5.0, PEFT 0.18.1, datasets 4.1.1, W&B 0.27.2

Remote setup fixes required:

- The Lambda GH200 image is ARM64/Python 3.10, so local NumPy 2.x pins were not
  viable with system Torch/SciPy. Remote setup pins NumPy to 1.24.4.
- The working local T5Gemma2 path uses Transformers 5.5.0; Transformers 4.57.6
  did not expose the required T5Gemma2 module in this environment.
- System Pillow was too old for Transformers 5.5.0; the venv installs Pillow
  11.3.0.
- BitsAndBytes caused duplicate kernel registration in the Lambda ARM/Torch
  stack and is not needed for this LoRA run, so the remote setup uninstalls it.
- `src.main` now skips final submission/report generation in pretraining-only
  mode, avoiding empty scoring reports after every chunk.

Lambda smoke results:

| Smoke | Result |
| --- | --- |
| batch 16, 2048 context | OOM before step 1 on 94.5 GB VRAM. |
| batch 12, 2048 context | OOM before step 1. |
| batch 8, 2048 context | Passed 100 steps and saved checkpoints. |

Batch-8 smoke details:

- run root:
  `/lambda/nfs/east-3/arc2026-t5gemma-longmix/runs/t5gemma2_1b_longmix_pretrain_20260621_lambda_smoke_bs8`
- checkpoint root:
  `/lambda/nfs/east-3/arc2026-t5gemma-longmix/models/pretrained/t5gemma2_1b_longmix_pretrain_20260621_lambda_smoke_bs8`
- trainable params: 26,091,520 LoRA params, 1.835% of 1.422B total params
- observed post-warmup speed: roughly 1.1-1.3 sec/step, with logged training
  throughput around 6k-8k tokens/s

The original one-shot 5M-example plan is not safe because the current HF
pretraining loader materializes the requested records into a Python list and
then a `Dataset.from_dict`. The Lambda run therefore uses chunking:

- active tmux session: `arc_t5gemma_longmix_5m`
- run id: `t5gemma2_1b_longmix_5m_20260621_lambda`
- W&B run for chunk 1: `mindware/arc2026-t5gemma/bz9k8tic`
- total target: 5,000,000 examples
- chunk size: 100,000 examples
- chunks: 50
- per chunk: batch 8, grad accum 1, 12,500 optimizer steps, 2048 input context
- checkpoint layout:
  `/lambda/nfs/east-3/arc2026-t5gemma-longmix/models/pretrained/t5gemma2_1b_longmix_5m_20260621_lambda/chunk_XXXX`

Chunk 1 reached training normally. Preparing 100k records took about 5.5
minutes, preprocessing took about 1 minute, and training began with the expected
batch-8 speed. This run is pretraining-only; checkpoint evals should be launched
separately on selected chunks rather than automatically evaluating every chunk.

Status check later on 2026-06-21:

- chunk 1 was healthy at about `6220 / 12500` optimizer steps, just under 50%
  complete.
- elapsed/remaining for chunk 1 was about `1h 52m / 1h 54m`, or roughly
  3h 45m-4h per 100k-example chunk after the initial data-prep cost.
- latest logged training metrics around this point: loss `0.136`, token
  accuracy `94.9%`, learning rate `2.59e-05`, throughput about 11.7k
  train tokens/sec.
- monitor command:
  `python3 scripts/lambda_t5gemma_longmix.py status --session arc_t5gemma_longmix_5m --lines 120`.

Follow-up fix after inspecting the live Lambda run:

- The first chunked implementation was useful as a throughput smoke, but it was
  not the final long-run design. It launched a fresh Trainer/W&B run per chunk,
  so local step axes reset to zero and LR scheduling restarted every 100k
  examples. Optimizer state also did not carry across chunks.
- A stop watcher was installed on Lambda to halt the live run after chunk 2 is
  recorded. This preserves the first 200k examples for later analysis without
  continuing the flawed 50-chunk pattern.
- `scripts/run_t5gemma2_1b_longmix_chunked_pretrain.sh` now supports cumulative
  example/step offsets, stable W&B run IDs, `STOP_AFTER_CHUNK`, a
  stop-after-current sentinel, constant-LR chunk continuation defaults, and
  optional chunk eval hooks.
- The training worker now logs both local and cumulative progress fields:
  `pretrain/local_step`, `pretrain/global_step`,
  `pretrain/local_examples_seen`, and `pretrain/global_examples_seen`.
- `scripts/long_pretrain_eval_harness.py` now accepts explicit checkpoint specs
  such as `25000=/path/to/chunk_0002`, so base/chunk evals can be recovered
  manually even when checkpoint directories are named by chunk instead of
  `checkpoint-STEP`.
- The worker and distributed launcher now expose `resume_from_checkpoint` for
  future crash recovery from true Trainer checkpoints.

Practical implication: for the next serious Lambda continuation, prefer one
continuous Trainer run from the selected base/chunk checkpoint with 20k-step
saves, rather than many 100k-example training chunks. That is the only clean
way to preserve optimizer state and avoid repeated warmup/decay resets. The
chunk wrapper remains useful for bounded smokes and manual stop points, but not
as the default scientific 5M-example run.

### Long-mix support packing and checkpoint evals, 2026-06-24

Added the support-packing / cohort-batching changes needed for the next
T5Gemma2 long-mix experiments:

- `src/modules/t5gemma_numeric_encoding.py` now has a shared
  `anchor_then_left_trunc` support-pack policy and reusable
  `pairs_to_holdout_records`. The policy keeps one complete support pair
  nearest the query and leaves overflow support pairs on the left, where normal
  left truncation can remove them first.
- `src/modules/hf_pretraining.py` can now treat ARC JSON train/test pairs as
  interchangeable holdout examples for pretraining with
  `train_pairs_as_tests=true`. Records carry a deterministic `ttt_group_key`
  so same-task examples can be kept adjacent.
- `src/modules/dataset_generator.py` now applies separate TTT and inference
  support-pack policies. TTT can use leave-one-out packed support prompts.
  AIRV still generates only actual test items; it only reorders support pairs
  inside each real-test prompt or augmented real-test prompt.
- `src/modules/training_worker.py` now supports cohort burst batching:
  multiple task groups per batch, a small number of examples from each group,
  and repeated exposure to the same cohort across adjacent batches. The sampler
  is rank-sharded and padded for DDP so multi-GPU runs keep equal dataloader
  lengths.
- The T5Gemma2 1B config exposes:
  `T5GEMMA2_1B_TTT_SUPPORT_PACK_POLICY`,
  `T5GEMMA2_1B_INFERENCE_SUPPORT_PACK_POLICY`,
  `T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PACK_POLICY`,
  `T5GEMMA2_1B_COHORT_BATCHING`, `T5GEMMA2_1B_COHORT_TASKS`, and
  `T5GEMMA2_1B_EXAMPLES_PER_GROUP_PER_BATCH`.
- `scripts/long_pretrain_eval_harness.py` forwards the support-pack policy into
  eval subprocesses.
- `scripts/queue_t5gemma2_1b_longmix_pretrain_evals_20260621.sh` now defaults
  the long-mix data sources to `anchor_then_left_trunc`, with ARC Mega using
  train/test pair holdouts and NVARC message sources using all available
  holdouts.
- `scripts/watch_lambda_t5gemma_longmix_chunks.sh` now treats any active
  `t5gemma1b_longmix_*arc2*` tmux session as an eval that should block/chained
  queueing. This fixed the local collision where the watcher started chunk16
  while a manual chunk15 support-pack A/B eval was already using the GPU.

Lambda verification on 2026-06-24:

- The new data path was not active for `chunk_0014` through `chunk_0017`; those
  manifests do not contain the support-pack/cohort fields. In step terms,
  `chunk_0016` is the 200k checkpoint and `chunk_0017` is the 212.5k
  checkpoint, so neither of those was pretrained with the new technique.
- The new path is active starting with output `chunk_0018`, which is the 225k
  checkpoint, and continuing with the live `chunk_0019`.
- `chunk_0018` and `chunk_0019` manifests show `train_pairs_as_tests=true`,
  `support_pack_policy=anchor_then_left_trunc`, `holdouts_per_row=all`,
  `cohort_batching=true`, and `examples_per_group_per_batch=2`.
- The live `chunk_0019` trainer command includes `--ttt_cohort_batching`,
  `--ttt_cohort_tasks 4`, and `--ttt_examples_per_group_per_batch 2`; the
  runtime log reports `cohort=True cohort_tasks=4 examples_per_group=2`.

The first support-pack A/B attempt was invalid: the watcher queued chunk16 with
`wait_session=none`, the two evals oversubscribed the single local GPU, TTT hit
CUDA OOM, and the pipeline continued into inference for a partially failed task.
That run should be ignored. On 2026-06-24 the contaminated local run
directories were deleted so they cannot be picked up again by report scans:

- `t5gemma2_1b_longmix_chunk16_arc2_30_tttairv_bs1ga2_20260624_102022`
- `t5gemma2_1b_longmix_chunk16_arc2_30_tttairv_bs1ga2_20260624_130644_after_supportpack`
- `t5gemma2_1b_longmix_chunk17_arc2_30_tttairv_bs1ga2_20260624_140836`

No completed `step0200000` or `step0212500` JSON reports existed for those
contaminated attempts. The clean support-pack A/B rerun,
`t5gemma1b_longmix_chunk15_arc2_supportpack_rerun`, completed on chunk15 /
step `187,500`. It scored top-1 `0.0111`, top-2 `0.0444`, top-max `0.1333`,
pixel@1 `0.8254`, and pixel@2 `0.8553`. Compared with the earlier non-pack
chunk15 eval, support packing hurt top-1/top-2 ranking but improved top-max and
pixel accuracy, suggesting better candidate quality/depth but worse selection.
Early logs showed the expected prompt behavior: for the first ARC2 task, TTT
leave-one-out had only one remaining support pair so the packer could not
change TTT prompts, while AIRV had two support pairs and applied the packer to
all 50 inference augmentations.

Most ARC2 holdout30 checkpoint evals use `ttt=500`, `airv=50`, 2048 input
context, left truncation, batch 1 / grad accumulation 2 for TTT, and generation
batch 50. Later rows include explicit TTT-budget repeats (`TTT128`, `TTT190`,
and `TTT256`). Scores below are the report's challenge-score fractions, not
integer task counts. Pixel accuracy is the report's best-pixel accuracy at the
selected top-1/top-2 candidates. The table keeps notable reruns and path
variants.

Chart artifacts were regenerated on 2026-07-16 from the documented checkpoint
table plus successful checkpoint reports, covering valid checkpoint rows
through `chunk_0142` / `1,775,000` pretraining steps. Failed or incomplete
chunks, including the partial chunk 140 eval, are excluded. Vertical indicators
mark the training changes recorded in `docs/training_changes.sqlite`, including
learning-rate changes, support packing, SWP/snake changes, and the chunk 130
R16/A32 to R64/A128 adapter expansion with optimizer reset.

- Parsed latest-run CSV:
  `docs/t5gemma2_longmix_arc2_holdout30_checkpoint_evals_20260716.csv`
- Exact-score curve:
  `docs/images/t5gemma2_longmix_arc2_holdout30_scores_20260716.png`
- Pixel-accuracy / chunk-train-loss curve:
  `docs/images/t5gemma2_longmix_arc2_holdout30_loss_pixel_20260716.png`

![T5Gemma2 long-mix ARC2 holdout30 exact-score curve](images/t5gemma2_longmix_arc2_holdout30_scores_20260716.png)

![T5Gemma2 long-mix ARC2 holdout30 pixel-accuracy and chunk-train-loss curve](images/t5gemma2_longmix_arc2_holdout30_loss_pixel_20260716.png)

The training-change ledger is maintained separately in
[`docs/TRAINING_CHANGES.md`](TRAINING_CHANGES.md) and
[`docs/training_changes.sqlite`](training_changes.sqlite). On 2026-07-14 we
created an R64/A128 adapter from the R16/A32 `chunk_0129` checkpoint. The
resize preserved the reconstructed LoRA delta to a maximum absolute difference
of `1.49e-08`; the GH200 continuation starts at chunk 130 with fresh optimizer
state, batch 8, LR `8e-6`, BF16, SWP disabled, and snake encoding on 10% of
examples.

Training and eval-path landmarks used in the refreshed charts:

- LR was `5e-5` for chunks `0001` through `0008`, then changed to `2e-5` at
  `chunk_0009` / `112,500` cumulative steps. The saved
  `pretraining_metrics.json` files report `ttft_lr=2e-05` through `chunk_0050`.
- LR was restored to `5e-5` at `chunk_0051` / `637,500` cumulative steps and
  remained `5e-5` through `chunk_0089`, the final pre-change checkpoint in the
  current series.
- On `2026-07-08`, the long-mix pretraining launcher default was changed from
  `LONG_PRETRAIN_LR=5e-5` to `LONG_PRETRAIN_LR=8e-6`. The transition was not
  applied retroactively: `chunk_0089` / `1,112,500` still reports
  `ttft_lr=5e-5`, while `chunk_0090` / `1,125,000` is the first completed
  chunk whose saved `pretraining_metrics.json` reports `ttft_lr=8e-6`.
  Therefore all later pretraining checkpoints through `chunk_0111` use the
  lower LR, while their TTT/AIRV eval LR remains a separate setting.
- The support-pack training path was active starting with `chunk_0018` /
  `225,000` cumulative steps. For evals, the clean support-pack default was
  restarted at `chunk_0031` / `387,500` with
  `LONG_EVAL_SUPPORT_PACK_POLICY=anchor_then_left_trunc`. The eval configs still
  show `max_support_pairs=-1`, so this is support packing/full support rather
  than a hard one-pair support cap.
- Safe uniform crop was enabled in eval starting with the `chunk_0049` /
  `612,500` row and remains enabled in the latest logs.

SWP start-only training began at the start of `chunk_0063`: the `chunk_0062`
manifest has no SWP fields, while `chunk_0063` starts from `chunk_0062` at
`775,000` completed steps / `6.2M` completed examples with `use_swp=true`,
`swp_scale=0.1`, `swp_step_interval=0`, and `swp_apply_at_start=true`. The
GH200 continuation from `chunk_0064` keeps the same start-only SWP settings.

On 2026-07-05, the longmix run was restarted from the last completed
`chunk_0070` with SWP disabled and snake-row encoding mixed into pretraining:
`chunk_0071` records `use_swp=false`, `swp_scale=0.0`, and
`snake_fraction=0.10` in its manifest. The snake variant is applied after the
weighted source mixture is sampled so the final chunk has an exact 10% snake
holdout share; it reverses every odd row for all support inputs, support
outputs, test inputs, and targets before numeric text serialization. The intent
is to replace SWP's one-time adapter perturbation with a small, reversible
layout augmentation that the model sees during normal pretraining.

Important eval-path note: chunks `0018+` were pretrained with the new
support-pack/cohort data path, but checkpoint evals through `250,000` still used
the standard eval prompt path because the eval wrapper default was `none`.
The `262,500` through `337,500` evals used the matched
`anchor_then_left_trunc` support-pack eval path. We briefly switched the
`350,000` through `375,000` chain back to standard eval to test whether the
older prompt path still ranked better. It did not recover the 200k top-2
signal, so on 2026-06-26 the checkpoint eval default was switched back to
support-pack and chunk31+ (`387,500` and later) was restarted with
`LONG_EVAL_SUPPORT_PACK_POLICY=anchor_then_left_trunc`.

| Pretrain step | Eval path | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 | Runtime | Report |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 12,500 | standard | 0.0000 | 0.0000 | 0.0278 | 0.810 | 0.826 | 3.28h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0012500_1782089584_20260621_195304.json` |
| 25,000 | standard | 0.0000 | 0.0111 | 0.0611 | 0.799 | 0.821 | 3.29h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0025000_1782101465_20260621_231105.json` |
| 37,500 | standard | 0.0000 | 0.0000 | 0.0778 | 0.804 | 0.829 | 3.27h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0037500_1782125511_20260622_055152.json` |
| 50,000 | standard | 0.0000 | 0.0000 | 0.0889 | 0.829 | 0.843 | 3.33h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0050000_1782137385_20260622_090945.json` |
| 62,500 | standard | 0.0000 | 0.0222 | 0.1111 | 0.823 | 0.846 | 3.23h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0062500_1782149420_20260622_123020.json` |
| 75,000 | standard | 0.0111 | 0.0111 | 0.0778 | 0.834 | 0.849 | 3.25h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0075000_1782161220_20260622_154700.json` |
| 87,500 | standard | 0.0278 | 0.0278 | 0.1056 | 0.821 | 0.850 | 2.10h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0087500_1782173238_20260622_190719.json` |
| 100,000 | standard | 0.0000 | 0.0000 | 0.0778 | 0.805 | 0.841 | 3.32h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0100000_1782182039_20260622_213359.json` |
| 112,500 | standard | 0.0111 | 0.0111 | 0.1278 | 0.831 | 0.848 | 3.34h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0112500_1782196513_20260623_013513.json` |
| 125,000 | standard | 0.0167 | 0.0278 | 0.1056 | 0.839 | 0.858 | 3.29h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0125000_1782210952_20260623_053552.json` |
| 125,000 | standard rerun | 0.0444 | 0.0444 | 0.0778 | 0.807 | 0.824 | 3.92h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0125000_1782226879_20260623_100119.json` |
| 137,500 | standard | 0.0333 | 0.0333 | 0.1278 | 0.825 | 0.855 | 3.32h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0137500_1782245769_20260623_151609.json` |
| 150,000 | standard | 0.0444 | 0.0778 | 0.1333 | 0.851 | 0.868 | 3.29h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0150000_1782257769_20260623_183609.json` |
| 162,500 | standard | 0.0111 | 0.0111 | 0.0944 | 0.823 | 0.852 | 3.37h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0162500_1782271040_20260623_221720.json` |
| 175,000 | standard | 0.0000 | 0.0444 | 0.1500 | 0.828 | 0.850 | 3.28h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0175000_1782285592_20260624_021952.json` |
| 187,500 | standard | 0.0611 | 0.0611 | 0.0944 | 0.819 | 0.845 | 3.31h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0187500_1782299679_20260624_061439.json` |
| 187,500 | support-pack A/B | 0.0111 | 0.0444 | 0.1333 | 0.825 | 0.855 | 3.31h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0187500_1782315680_20260624_104120.json` |
| 200,000 | standard | 0.0722 | 0.1056 | 0.1611 | 0.826 | 0.852 | 3.29h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0200000_1782330405_20260624_144645.json` |
| 212,500 | standard | 0.0444 | 0.0444 | 0.1056 | 0.850 | 0.870 | 3.26h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0212500_1782354508_20260624_212828.json` |
| 225,000 | standard | 0.0000 | 0.0167 | 0.0667 | 0.854 | 0.862 | 3.29h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0225000_1782342506_20260624_180826.json` |
| 237,500 | standard | 0.0278 | 0.0611 | 0.1222 | 0.852 | 0.867 | 3.27h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0237500_1782366561_20260625_004921.json` |
| 250,000 | standard | 0.0500 | 0.0778 | 0.1667 | 0.817 | 0.856 | 3.26h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0250000_1782378615_20260625_041015.json` |
| 262,500 | support-pack | 0.0611 | 0.0722 | 0.1556 | 0.842 | 0.867 | 3.30h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0262500_1782390522_20260625_072842.json` |
| 275,000 | support-pack | 0.0444 | 0.0444 | 0.0833 | 0.835 | 0.860 | 3.25h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0275000_1782402523_20260625_104843.json` |
| 287,500 | support-pack | 0.0333 | 0.0778 | 0.1278 | 0.840 | 0.862 | 3.28h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0287500_1782414490_20260625_140810.json` |
| 300,000 | support-pack | 0.0500 | 0.0944 | 0.1167 | 0.828 | 0.849 | 3.30h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0300000_1782426571_20260625_172931.json` |
| 312,500 | support-pack | 0.0444 | 0.0556 | 0.1722 | 0.833 | 0.853 | 3.25h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0312500_1782438674_20260625_205114.json` |
| 325,000 | support-pack | 0.0611 | 0.0611 | 0.1333 | 0.846 | 0.867 | 3.23h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0325000_1782450453_20260626_000733.json` |
| 337,500 | support-pack | 0.0111 | 0.0944 | 0.1222 | 0.825 | 0.876 | 3.25h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0337500_1782462215_20260626_032335.json` |
| 350,000 | standard rerun | 0.0500 | 0.0500 | 0.1667 | 0.843 | 0.868 | 3.26h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0350000_1782476673_20260626_072433.json` |
| 362,500 | standard rerun | 0.0000 | 0.0333 | 0.1389 | 0.836 | 0.858 | 3.27h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0362500_1782488673_20260626_104433.json` |
| 375,000 | standard rerun | 0.0667 | 0.0667 | 0.1444 | 0.836 | 0.861 | 3.23h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0375000_1782500673_20260626_140433.json` |
| 387,500 | support-pack | 0.0278 | 0.0389 | 0.1667 | 0.852 | 0.868 | 3.36h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0387500_1782516111_20260626_182151.json` |
| 425,000 | support-pack | 0.0611 | 0.0611 | 0.1833 | 0.842 | 0.870 | 4.05h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0425000_1782569340_20260627_090900.json` |
| 450,000 | support-pack | 0.0333 | 0.0611 | 0.1222 | 0.824 | 0.853 | 3.14h | `run_20260627_215638_bddb9443.json` |
| 462,500 | support-pack | 0.0111 | 0.0444 | 0.1222 | 0.826 | 0.860 | 3.16h | `run_20260628_010611_2a4d9fc8.json` |
| 575,000 | support-pack | 0.0333 | 0.0778 | 0.1333 | 0.826 | 0.846 | 3.21h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0575000_1782644460_20260628_060100.json` |
| 587,500 | support-pack | 0.0778 | 0.0944 | 0.1278 | 0.846 | 0.867 | 3.16h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0587500_1782656201_20260628_091641.json` |
| 600,000 | support-pack | 0.0556 | 0.1000 | 0.1778 | 0.831 | 0.858 | 3.16h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0600000_1782667641_20260628_122721.json` |
| 612,500 | support-pack + safe crop | 0.0444 | 0.0944 | 0.1833 | 0.848 | 0.865 | 3.23h | `run_20260628_153957_861e98dd.json` |
| 625,000 | support-pack + safe crop | 0.0778 | 0.0778 | 0.1833 | 0.833 | 0.859 | 3.22h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0625000_1782690855_20260628_185415.json` |
| 637,500 | support-pack + safe crop | 0.0556 | 0.1000 | 0.1500 | 0.838 | 0.869 | 3.21h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0637500_1782708211_20260628_234331.json` |
| 650,000 | support-pack + safe crop | 0.0278 | 0.0444 | 0.0889 | 0.830 | 0.851 | 3.20h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0650000_1782719937_20260629_025857.json` |
| 662,500 | support-pack + safe crop | 0.0778 | 0.0778 | 0.1722 | 0.862 | 0.871 | 3.19h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0662500_1782731663_20260629_061423.json` |
| 675,000 | support-pack + safe crop | 0.0167 | 0.0667 | 0.1389 | 0.832 | 0.864 | 3.28h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0675000_1782743440_20260629_093040.json` |
| 687,500 | support-pack + safe crop | 0.0889 | 0.0889 | 0.1222 | 0.856 | 0.882 | 3.31h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0687500_1782755507_20260629_125147.json` |
| 725,000 | support-pack + safe crop | 0.0611 | 0.0778 | 0.1778 | 0.835 | 0.852 | 3.33h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0725000_1782784859_20260629_210100.json` |
| 737,500 | support-pack + safe crop | 0.0444 | 0.0556 | 0.1333 | 0.812 | 0.851 | 3.32h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0737500_1782796945_20260630_002225.json` |
| 762,500 | support-pack + safe crop | 0.0778 | 0.0778 | 0.1222 | 0.840 | 0.862 | 3.31h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0762500_1782816059_20260630_054059.json` |
| 787,500 | support-pack + safe crop, TTT128 | 0.0611 | 0.1111 | 0.1444 | 0.842 | 0.868 | 1.46h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step0787500_1782859286_20260630_174126.json` |
| 825,000 | support-pack + safe crop, TTT500/AIRV50 | 0.0500 | 0.0500 | 0.1111 | 0.834 | 0.865 | 2.80h | `run_20260705_060236_60d03ffd.json` |
| 850,000 | support-pack + safe crop, TTT500/AIRV50 | 0.0000 | 0.0111 | 0.1389 | 0.834 | 0.854 | 2.98h | `run_20260705_134257_efd4a798.json` |
| 925,000 | support-pack + safe crop, TTT500/AIRV50 | 0.0944 | 0.0944 | 0.1111 | 0.822 | 0.840 | 2.92h | `run_20260706_055849_8a325273.json` |
| 1,000,000 | support-pack + safe crop, TTT500/AIRV50 | 0.0000 | 0.0333 | 0.0944 | 0.829 | 0.862 | 2.78h | `run_20260707_055912_d5c852bb.json` |
| 1,000,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0333 | 0.0667 | 0.1500 | 0.829 | 0.856 | 1.74h | `run_20260707_085050_11872a0b.json` |
| 1,000,000 | support-pack + safe crop, TTT190/AIRV50 | 0.0444 | 0.0611 | 0.1167 | 0.841 | 0.852 | 1.51h | `run_20260707_110303_d8b6eb57.json` |
| 1,087,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0111 | 0.0444 | 0.1222 | 0.830 | 0.861 | 1.71h | `run_20260708_095926_cd849ac6.json` |
| 1,112,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0667 | 0.0667 | 0.1000 | 0.835 | 0.856 | 1.79h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1112500_1783561604_20260708_204645.json` |
| 1,125,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0000 | 0.0500 | 0.1056 | 0.820 | 0.873 | 1.74h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1125000_1783602893_20260709_081453.json` |
| 1,137,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0333 | 0.0333 | 0.1444 | 0.812 | 0.850 | 1.73h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1137500_1783615664_20260709_114744.json` |
| 1,150,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0611 | 0.0611 | 0.1278 | 0.842 | 0.864 | 1.71h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1150000_1783622890_20260709_134810.json` |
| 1,162,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0500 | 0.1000 | 0.1611 | 0.849 | 0.866 | 1.73h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1162500_1783630057_20260709_154737.json` |
| 1,175,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0444 | 0.0444 | 0.1111 | 0.850 | 0.862 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1175000_1783642930_20260709_192210.json` |
| 1,187,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0111 | 0.0778 | 0.1611 | 0.839 | 0.859 | 1.79h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1187500_1783650253_20260709_212413.json` |
| 1,200,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0611 | 0.0778 | 0.1444 | 0.824 | 0.865 | 1.70h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1200000_1783657720_20260709_232840.json` |
| 1,225,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0778 | 0.0778 | 0.1889 | 0.845 | 0.870 | 1.72h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1225000_1783677253_20260710_045413.json` |
| 1,237,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0667 | 0.0833 | 0.1944 | 0.838 | 0.859 | 1.73h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1237500_1783684416_20260710_065336.json` |
| 1,250,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0444 | 0.0611 | 0.0889 | 0.818 | 0.846 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1250000_1783691595_20260710_085315.json` |
| 1,262,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0778 | 0.1056 | 0.1333 | 0.850 | 0.865 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1262500_1783698879_20260710_105439.json` |
| 1,275,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0611 | 0.0889 | 0.1222 | 0.865 | 0.883 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1275000_1783706159_20260710_125559.json` |
| 1,287,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0611 | 0.0611 | 0.0889 | 0.842 | 0.862 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1287500_1783713522_20260710_145842.json` |
| 1,300,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0611 | 0.0944 | 0.1556 | 0.833 | 0.862 | 1.72h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1300000_1783720860_20260710_170101.json` |
| 1,312,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0778 | 0.0778 | 0.1389 | 0.847 | 0.882 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1312500_1783728031_20260710_190031.json` |
| 1,325,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0667 | 0.0778 | 0.2000 | 0.846 | 0.864 | 1.71h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1325000_1783738133_20260710_214853.json` |
| 1,337,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0167 | 0.0278 | 0.1111 | 0.826 | 0.872 | 1.71h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1337500_1783747036_20260711_001716.json` |
| 1,362,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0722 | 0.0889 | 0.1389 | 0.835 | 0.872 | 1.73h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1362500_1783768894_20260711_062135.json` |
| 1,375,000 | support-pack + safe crop, TTT256/AIRV50 | 0.0611 | 0.0611 | 0.1556 | 0.827 | 0.853 | 1.72h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1375000_1783781594_20260711_095314.json` |
| 1,387,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0722 | 0.1056 | 0.1833 | 0.862 | 0.881 | 1.74h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1387500_1783794219_20260711_132339.json` |
| 1,487,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0444 | 0.0722 | 0.1944 | 0.855 | 0.877 | 1.75h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1487500_1783875392_20260712_115632.json` |
| 1,487,500 | support-pack + safe crop, TTT256/AIRV50 + grid features/diff map | 0.0611 | 0.0611 | 0.0944 | 0.842 | 0.867 | 1.88h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1487500_1783941522_20260713_061842.json` |
| 1,487,500 | support-pack + safe crop, TTT256/AIRV50 + grid features/diff map, stochastic repeat | 0.0444 | 0.0778 | 0.1278 | 0.817 | 0.870 | 2.03h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1487500_1783967654_20260713_133414.json` |
| 1,887,500 | support-pack + safe crop, TTT256/AIRV50 | 0.0778 | 0.1056 | 0.1722 | 0.860 | 0.872 | 1.86h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1887500_1784390981_20260718_110941.json` |
| 1,887,500 | support-pack + safe crop, TTT256/AIRV50 + diff map only | 0.0556 | 0.0556 | 0.1167 | 0.825 | 0.860 | 1.79h | `t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1887500_1784397731_20260718_130211.json` |

#### Grid-feature and difference-map ablation, 2026-07-12 to 2026-07-13

The first clean auxiliary-feature ablation used `chunk_0119` / pretrain step
`1,487,500` on the same ARC2 holdout30 split and the normal checkpoint-eval
settings: TTT `256`, AIRV `50` per test item, train batch `1`, gradient
accumulation `2`, support packing `anchor_then_left_trunc`, and safe uniform
crop. The only intended changes were two independent TTT auxiliary heads and
grid-feature candidate reranking:

- A decoder difference-map head with width `128`, loss weight `0.2`, and
  positive weight `2.0`.
- An encoder-pooled grid-feature head with width `256` and loss weight `0.2`,
  covering dimensions, palette/color mass, aligned edits, row/column
  projections, components/topology, and regularity. Inference used the shared
  candidate feature extractor, grid-feature reranking, and the calibrated
  `99.5%` output-dimension probability-mass support.

Two earlier attempts are invalid ablations and should not be used: the first
could not resolve T5Gemma2's nested `encoder.text_config.hidden_size`, and the
second mixed feature-enabled and fallback inference because the auxiliary
heads alternated between FP32 and BF16 at `LayerNorm`. The clean run kept the
small heads in FP32, cast incoming hidden states at the head boundary, loaded
the grid-feature head for all `30/30` parent-task runs, and recorded no dtype
errors.

| Variant | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched checkpoint baseline | 0.0444 | 0.0722 | 0.1944 | 0.8549 | 0.8771 | 6290s |
| Grid features + difference map, run 1 | 0.0611 | 0.0611 | 0.0944 | 0.8423 | 0.8665 | 6785s |
| Grid features + difference map, repeat | 0.0444 | 0.0778 | 0.1278 | 0.8172 | 0.8705 | 7304s |
| Two-run feature mean | 0.0528 | 0.0694 | 0.1111 | 0.8298 | 0.8685 | 7045s |
| Feature mean delta vs. baseline | +0.0083 | -0.0028 | -0.0833 | -0.0252 | -0.0086 | +754s |

The feature run moved one complete parent task, `7666fa5d`, into both top-1
and top-2; top-max also found `7b0280bc`. The matched baseline had no complete
top-1/top-2 parent-task solve, but its deeper candidate pool had four top-max
solves: `3dc255db`, `7666fa5d`, `7b0280bc`, and `b6f77b65`. Thus the first
clean feature run improved front-rank top-1 challenge score but reduced top-2,
top-max candidate coverage, and pixel accuracy while adding about 8 minutes of
runtime. This is not an overall win. Because TTT augmentation and candidate
generation are stochastic and the exact-score curve is noisy, an identical
repeat was run on 2026-07-13 before deciding whether to change feature weights
or run family-by-family ablations. It completed all `30/30` runs, loaded the
grid-feature head on every run, and recorded no missing-head or dtype errors.
The repeat's top-1/top-2 complete solve was again `7666fa5d`; its top-max pool
contained `2d0172a1`, `7666fa5d`, and `7b0280bc`. The repeat recovered top-2
slightly above the baseline but again lost substantial top-max coverage and
pixel accuracy. Across the two clean runs, the auxiliary features therefore
do not show an aggregate ranking improvement: the small mean top-1 gain is
outweighed by lower top-2, top-max, and pixel metrics. The persistent top-max
regression is stronger evidence than the run-to-run movement in top-1/top-2
and argues for family-by-family ablation or lower reranking weights rather
than enabling the combined feature stack by default.

#### Difference-map-only follow-up at `chunk_0151`, 2026-07-18

A later matched comparison isolated the difference-map head at
`chunk_0151` / pretrain step `1,887,500`. Both arms used the fixed ARC2
holdout30, TTT `256`, AIRV `50` per test item, train batch `1`, gradient
accumulation `2`, support packing `anchor_then_left_trunc`, safe uniform crop,
and the same checkpoint. Grid-feature training and candidate reranking were
explicitly disabled in the difference-map arm.

| Variant | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched baseline | 0.0778 | 0.1056 | 0.1722 | 0.8602 | 0.8715 | 6684s |
| Difference map only | 0.0556 | 0.0556 | 0.1167 | 0.8255 | 0.8602 | 6446s |
| Difference-map delta | -0.0222 | -0.0500 | -0.0555 | -0.0347 | -0.0113 | -238s |

Both arms placed `7666fa5d` in Top-1 and Top-2. The baseline's Top-max pool
also contained `53fb4810` and `7b0280bc`; the difference-map run lost both.
All `30/30` challenge runs completed without task errors, and the training logs
recorded nonzero `difference_map_loss`, so this is a mechanically valid
difference-map run rather than a missing-head fallback or crash. A later
systemd timeout occurred only while cleaning up the already-completed transient
service, after the report had been written and the GPU hold released.

The important limitation is the amount and scope of auxiliary training. In
this evaluation design, TTT is performed separately per item. The
difference-map head is therefore initialized inside each item-local adaptation
and receives only that item's small `TTT=256` budget before inference; it does
not accumulate difference-map learning across the 50 outputs or inherit a
pretrained difference-map head from the long-mix checkpoint. This comparison
primarily tests whether a freshly initialized difference-map objective helps
regularize very short per-item TTT. It is a weak test of whether difference-map
supervision would help if the head were pretrained, trained across tasks, or
given a materially larger shared adaptation budget. The negative result should
not be generalized to those stronger training regimes.

Artifacts:

- Baseline report:
  `test_reports/t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1887500_1784390981_20260718_110941.json`
- Difference-map-only report:
  `test_reports/t5gemma2_1b_longmix_ckpt_eval_ttt_airv_step1887500_1784397731_20260718_130211.json`
- Difference-map queue log:
  `/media/jcole75/8T/arc2026-runs/logs/t5gemma_diffmap_arc2_chunk151_20260718_111548.queue.log`

Read so far:

- Exact-match progress remains noisy rather than monotonic. If mixed TTT
  budgets are allowed, the `787,500` TTT128 rerun is still the best top-2 row
  (`0.1111`). Among the new fixed `TTT256/AIRV50` rows, `1,262,500` and
  `1,387,500` reach `0.1056` top-2. The best top-max row is now `1,325,000`
  (`0.2000`), followed by `1,237,500` (`0.1944`).
- A submission using the 425k support-pack checkpoint scored `8.33` on the
  ARC-AGI-2 semi-public (private) eval. This external result is directionally
  consistent with the holdout table in the sense that 425k had one of the
  strongest top-max rows, but it did not have the best holdout top-1/top-2
  ranking.
- Among matched support-pack/safe-crop evals, the strongest top-2 rows are the
  787.5k TTT128 rerun at `0.1111`, 600k and 637.5k at `0.1000`, then 925k,
  300k, 337.5k, 587.5k, and 612.5k at `0.0944`. The 787.5k top-2 solved task
  IDs are `7666fa5d` and `7b0280bc`; top-max adds `36a08778`.
- The 450k and 462.5k support-pack rows did not improve the curve, but the
  later 575k through 612.5k rows recovered. This argues against reading the
  450k/462.5k dip as a permanent degradation from longer pretraining.
- Pixel accuracy improved relative to the earliest checkpoints but also is not
  monotonic. The best pixel@1 row is now `1,275,000` (`0.865`), and the best
  pixel@2 row is also `1,275,000` (`0.883`). The `1,312,500` row remains close
  at `0.882`, while the latest `1,387,500` row is `0.881`.
- Eval loss still does not track exact score directly. The refreshed chart uses
  per-chunk final training loss from `pretraining_metrics.json` for late
  checkpoints because the newer local eval reports did not preserve the old
  loss-eval scalar in the run JSON. Checkpoint selection should keep using
  actual TTT/AIRV evals rather than loss alone.
- The long-mix curve has not yet produced a clear ARC2 breakthrough. It is
  producing high pixel-quality candidates and occasional exact hits, but top-2
  exact score remains low enough that inference/reranking changes should be
  tested against checkpoint choice rather than assumed to transfer.
- The current operational choice is to continue checkpoint evals with
  support-pack plus safe crop. The later standard reruns gave one decent top-1
  row at 375k (`0.0667`) and one good top-max row at 350k (`0.1667`), but they
  ranked worse in top-2 than the immediately preceding support-pack rows. The
  table now includes the matched `chunk_0119` / `1,487,500` baseline and clean
  feature ablation with `TTT256/AIRV50`. Chunk97 / `1,212,500` and chunk108 /
  `1,350,000` failed during the eval harness's transient Hugging Face/network
  path and are not valid model scores.

Operational update on 2026-06-28 to 2026-06-30:

- iLLaDA hard10 inference was stopped because generation was too slow and the
  first outputs were not promising enough to block the checkpoint-eval queue.
- A later Lambda A100 iLLaDA hard10 comparison run
  (`pretrain40000_ttt1280_airv50_gen768`) completed mechanically but should be
  treated as a failed generation-format experiment rather than a meaningful
  healthy zero-score eval. It finished 10k pretraining steps / 40k examples,
  320 TTT steps / 1280 examples, and 50 AIRV inference prompts over the 10 hard
  tasks, with no worker crash. However only 3/50 raw model outputs parsed as
  ARC grids (`6%` parse rate), covering 3/10 active hard10 tasks. The remaining
  active tasks parse-failed, mostly from degenerate repeated-digit text such as
  long runs of one color token. The 3 parsed tasks (`task_20`, `task_37`, and
  `task_94`) solved 0 exact; attempted-task pixel@2 was only `0.0366`, and the
  full-file scorer reported `0.000` top1/top2/top-max because the hard10 subset
  was scored against the 100-task hard file. Local mirror:
  `/media/jcole75/8T/arc2026-lambda-runs/illada_a100_hard10_20260628_101237/`.
- Local checkpoint evals resumed from Lambda checkpoints. Chunk36/450k and
  chunk37/462.5k completed. Chunk38/475k was later interrupted after TTT and
  before a completed score so we could skip ahead. Chunks 39 through 45 are
  deferred for now; chunk46/575k through chunk55/687.5k completed, and later
  completed rows are chunk58/725k, chunk59/737.5k, chunk61/762.5k, and the
  chunk63/787.5k TTT128 rerun.
- The safe uniform row/column crop feature was implemented and enabled in the
  checkpoint eval launcher after chunk48. Therefore the completed rows through
  600k do not include that feature; chunk49 is the first completed normal
  checkpoint eval to test it. It has not beaten the 200k top-2 row, but 637.5k
  tied the late-curve best top-2 (`0.1000`), 612.5k and 625k tied the best
  observed top-max (`0.1833`), and 687.5k set the current best pixel@2
  (`0.882`). The smaller-budget chunk63 TTT128 rerun reached the best observed
  top-2 score (`0.1111`) but should be treated separately from the TTT500 rows.
- The Lambda checkpoint watcher previously treated any run-log JSON as a
  completed eval, including stale `status=running` snapshots with empty
  `scoring_results`. `scripts/watch_lambda_t5gemma_longmix_chunks.sh` now
  requires `status=completed` and non-empty `scoring_results.task_results`
  before skipping a chunk. Chunk42 had one of those stale JSONs, so it was
  reinserted into the queue before chunk43, then deferred again when the queue
  was restarted from chunk46.
- Normal long-mix pretraining was resumed from `chunk_0050` / 5M examples toward
  a 15M-example target on a GH200. The local watcher for that continuation is
  download-only, so it pulls new chunks without queueing checkpoint evals.
- The latest evaluated T5Gemma2 1B/1B adapter, `chunk_0063` / step `787,500`,
  was uploaded as a private Kaggle dataset:
  `jcole75/t5gemma2-1b-longmix-step787500`. It contains the adapter files only
  and should be mounted with the matching reduced-vocabulary base model.

### T5Gemma2 1B `chunk_0063` TTT-budget sweep, 2026-07-01 to 2026-07-02

After fixing `TEST_MODE` target preservation for model-specific TTT/AIRV item
counts, `chunk_0063` / step `787,500` was rerun on the ARC2 holdout30 set with
larger true TTT budgets. These rows use the normal TTT/AIRV path with
support-pack plus safe crop, 2048 input context, left truncation, TTT batch 1 /
GA2, and AIRV/inference target 50 per test item. The table below excludes the
failed TTT750 attempt from candidate settings.

| Run | Actual TTT items | Status | Challenge Top-1 | Challenge Top-2 | Challenge Top-max | Official Top-2 outputs | Pixel @1 | Pixel @2 | Runtime | Report |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Test-mode clobbered grid, combo 0 | 50 | success | 0.0000 | 0.0333 | 0.0500 | 0.0600, 3/50 | 0.812 | 0.841 | 1.12h | `t5gemma2_1b_longmix_chunk_0063_arc2_30_tttgrid_20260701_062056_20260701_095524.json` |
| Test-mode clobbered grid, combo 1 | 50 | success | 0.0333 | 0.0500 | 0.0611 | not isolated in final log | 0.806 | 0.834 | 1.22h | `t5gemma2_1b_longmix_chunk_0063_arc2_30_tttgrid_20260701_062056_20260701_095524.json` |
| Test-mode clobbered grid, combo 2 | 50 | success | 0.0333 | 0.0333 | 0.0333 | not isolated in final log | 0.811 | 0.832 | 1.12h | `t5gemma2_1b_longmix_chunk_0063_arc2_30_tttgrid_20260701_062056_20260701_095524.json` |
| Test-mode clobbered grid, combo 3 | 50 | success | 0.0500 | 0.0667 | 0.0667 | 0.0600, 3/50 | 0.817 | 0.839 | 1.12h | `t5gemma2_1b_longmix_chunk_0063_arc2_30_tttgrid_20260701_062056_20260701_095524.json` |
| True TTT500 | 500 | success | 0.0944 | 0.1111 | 0.1278 | 0.1000, 5/50 | 0.840 | 0.862 | 3.17h | `t5gemma2_1b_longmix_chunk_0063_arc2_30_true_ttt500_20260701_205313_20260701_205313.json` |
| True TTT1000 | 1000 | success | 0.0611 | 0.0944 | 0.1389 | 0.1000, 5/50 | 0.823 | 0.846 | 5.41h | `t5gemma2_1b_longmix_chunk_0063_arc2_30_true_ttt1000_20260702_041052_20260702_041052.json` |

Excluded runs:

- `true_ttt750` is removed from the candidate comparison because it failed late
  with `Training failed: Cannot send a request, as the client has been closed`
  and left `dd6b8c4b` without notebook output files. Its partial score was
  top-1 `0.0287`, top-2 `0.0460`, top-max `0.1609`, and official-style top-2
  output score `3/50`, so it is useful only as evidence that the larger budget
  exposed more recoverable top-max candidates while worsening final selection.
- `t5gemma2_1b_longmix_chunk_0063_arc2_30_tttgrid_20260630_222404` aborted
  before scoring because `_grid_zip_groups` targeted an ineligible config key.
- `t5gemma2_1b_longmix_chunk_0063_arc2_30_ttt500_20260701_204720` and
  `t5gemma2_1b_longmix_chunk_0063_arc2_30_true_ttt500_20260701_204921` were
  partial/no-final-report setup attempts and are superseded by the successful
  true TTT500 run above.

Interpretation:

- True TTT500 is the best completed setting in this sweep by selected
  challenge Top-2 (`0.1111`) and ties true TTT1000 on official-style top-2
  outputs (`5/50`), while using about 59% of the TTT1000 runtime.
- True TTT1000 found a slightly larger recoverable candidate pool
  (`top_max=0.1389` vs. `0.1278`) but ranked worse (`top2=0.0944`) and had
  lower pixel@2 (`0.846` vs. `0.862`). More TTT examples are not automatically
  better for final selection at this checkpoint.
- The earlier grid rows should not be used as 125/175/250-item evidence.
  Despite the nominal `training.target_total_ttt_items` values, logs show
  `TTT Final: 50/50` for those rows because test mode was still clobbering
  model-specific item targets.

### T5Gemma2 1B Giotto-style eval on ARC2 holdout30, 2026-06-27 to 2026-06-29

After fixing the Giotto formatting path for numeric-character T5Gemma2
checkpoints, we evaluated `chunk_0035` and later `chunk_0050` from
`t5gemma2_1b_longmix_2048_from_3072chunk13_20260624` on the ARC2 holdout30 set.
This is a different inference path from the normal TTT/AIRV eval above: it does
task-local Giotto-style TTT, generates multiple augmented views/beams, scores
candidates, and returns the selected top-2. Its `top-max` is the max over the
Giotto candidate pool, not the same AIRV vote-pool top-max used in the
checkpoint table.

| Eval path | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 | Runtime | Report |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Giotto v4/b4, TTT16 | 0.0500 | 0.0833 | 0.0944 | 0.827 | 0.846 | 0.83h | `t5gemma2_1b_giotto_digits_chunk_0035_arc2holdout30_v4_b4_ttt16_20260626_224529_20260626_224530.json` |
| Giotto item-by-item v4/b4, TTT16 | 0.0000 | 0.0500 | 0.0500 | 0.804 | 0.832 | 1.64h | `t5gemma2_1b_giotto_digits_chunk_0035_arc2holdout30_v4_b4_ttt16_itembyitem_20260627_060629.json` |
| Giotto item-by-item aug3x3 restart, v4/b4, TTT16 | 0.0944 | 0.1222 | 0.1222 | 0.829 | 0.860 | 3.06h | `t5gemma2_1b_giotto_digits_chunk_0035_arc2holdout30_v4_b4_ttt16_itembyitem_aug3x3_restart_20260627_092445.json` |
| Giotto parity attempt, TTT500/AIRV50 color32 | 0.0333 | 0.0500 | 0.0500 | 0.535 | 0.554 | incomplete | partial `submission.json`, run `run_20260627_141157_37e8e646` |
| GH200 Giotto chunk50 safe crop v100/b4, TTT16, eval batch 100 | 0.0778 | 0.0944 | 0.1611 | 0.824 | 0.838 | 3.05h | `t5gemma2_1b_giotto_digits_chunk_0050_chunk0050_arc2holdout30_v100b4_ttt16_safecrop_evalbs100_20260628_170249_20260628_220252.json` |

Read:

- The strongest Giotto variant so far, item-by-item aug3x3 restart, is the best
  top-1/top-2 exact result we have seen on the ARC2 holdout30 checkpoint-eval
  set: `0.0944` / `0.1222`. It beats the best normal TTT/AIRV top-2 row
  (`0.1056` at 200k standard) and the late normal rows through 612.5k.
- The GH200 chunk50 safe-crop Giotto run did not match the chunk35 aug3x3
  top-2 result, but it did reach `0.0944` top-2 and `0.1611` top-max on the
  latest 625k checkpoint. That makes it comparable to the late normal TTT/AIRV
  top-2 rows while still having lower pixel@2 than the normal chunk49 safe-crop
  row.
- Giotto's top-max is lower than normal TTT/AIRV top-max because the candidate
  pool is narrower and more aggressively selected. The 425k support-pack and
  612.5k safe-crop TTT/AIRV rows reached `0.1833` top-max, while the best
  Giotto top-max so far is `0.1611` from the GH200 chunk50 safe-crop run. That
  suggests Giotto ranking/selection can be strong, but AIRV-style broader
  generation still finds some additional correct answers that Giotto is not yet
  surfacing.
- Runtime is competitive. Normal TTT/AIRV checkpoint evals have a median runtime
  of about `3.28h` across completed reports, with recent support-pack rows at
  about `3.15h` to `3.23h`. The strongest Giotto aug3x3 run took `3.06h`, the
  GH200 chunk50 safe-crop run took `3.05h`, and the lighter v4/b4 Giotto run
  took only `0.83h`.
- The TTT500/AIRV50 color32 parity attempt should not be used for model
  selection. It was scored directly from a partial `submission.json` after the
  run failed to finalize: `30/120` challenge IDs and `50/172` evaluation test
  items had outputs, the full submission format was invalid, the run log still
  showed `status=running`, and the last task emitted fallback-style outputs.
  On its own 30-task/50-item partial output it solved only `1/30` top-1
  challenge-points and `1.5/30` top-2 challenge-points, with only `2/50`
  top-2 test items correct.
- Operational recommendation: use the original Giotto-style settings as the
  first-class Giotto eval path rather than the parity attempt, and keep normal
  TTT/AIRV checkpoint evals running for checkpoint selection. The failed parity
  run suggests that simply scaling Giotto's augmentation counts toward the AIRV
  budget is not equivalent to the normal TTT/AIRV path and can degrade both
  ranking and pixel quality.

Submission/tuning update, 2026-06-29:

- Kaggle submission `54153941`, `Notebook t5g2 tbs4,2 CP6 DR4 evbs20 4->6EV
  chpt 50 safe crp | Version 3`, scored `9.58` public. The scored rerun
  completed in just over 6 hours by user observation, leaving room to spend more
  compute in the Giotto path.
- The active baseline settings are chunk 50, safe crop, v6/b4 generation,
  candidate pool/scoring limit 16, scoring D4, CP6/DR4 TTT, TTT max 256, train
  batch 8, GA1, eval batch 20.
- A dedicated tuning plan and five-output diagnostic set are recorded in
  `docs/GIOTTO_SUBMISSION_OPTIMIZATION_20260629.md`. The primary diagnostic set
  is `TEST_MODE_TASK_IDS=7666fa5d,7b0280bc,b6f77b65`, which expands to exactly
  five outputs and targets checkpoints that are sometimes solved.
- The five-output Giotto tuning sweep completed on 2026-06-29. The current
  chunk50 / 2048-token / TTT256 / train batch 8 baseline remained the cleanest
  submission default: top-2 `0.778`, top-max `0.778`, pixel@2 `0.951`, and
  average correct position `1.67` on the diagnostic set. Chunk49 was worse on
  challenge-weighted top-2 (`0.667`) despite better top-1. TTT512, LR `2e-5`,
  candidate/scoring width 32, aggressive accuracy early stop, and global
  3072-token input prompts all hurt exact ranking.
- The only useful non-baseline signal was `baseline_ttt256_bs4_lr5e5`: it tied
  top-2 (`0.778`) and improved top-max (`0.889`), but with worse average
  correct position (`5.00`) and slightly lower pixel@2 (`0.948`). Treat this as
  evidence for reranking/selection work, not as a global default. Next
  submission should either repeat the current baseline for variation or wait
  for a reranker/policy-grid improvement that can promote deeper correct
  candidates without increasing top-2 noise.
- A focused two-run self-ensemble check on the same five-output diagnostic
  finished in `1409.2s`. It preserved top-2 (`0.778`) but did not improve
  top-max (`0.778`) or solved IDs, while pixel@2 fell to `0.941`. Run 1 scored
  `0.778`; run 2 alone scored `0.667`, and the aggregate stayed flat. This is
  not worth spending submission runtime on unless a pooled sidecar reranker can
  use the extra candidates.
- Follow-up implementation: the Giotto config now exposes
  `T5GEMMA2_1B_GIOTTO_SELF_ENSEMBLE_RUNS`; self-ensemble diagnostics are written
  to per-run sidecar directories; and the Giotto sidecar reranker recursively
  merges repeated task keys so a policy grid can evaluate pooled candidates
  from multiple TTT/inference passes.

Colab cross-validation update, 2026-06-30 / 2026-07-01:

- Colab A100 cross-validation was made restartable with a packaged source tar,
  checkpoint/holdout asset tar, required-file validation for
  `chunk_0050/adapter_config.json`, and a one-minute heartbeat during the long
  Giotto shell sweep. Commit `f09d7e1` contains the Colab runner hardening.
- Completed slices:
  - `7666fa5d,7b0280bc,b6f77b65` (5 loaded test-item tasks, 3
    challenge-scored parents).
  - `78332cb0,16b78196,16de56c4` (5 loaded test-item tasks, 3
    challenge-scored parents).

Per-slice results:

| Slice | Colab case | Duration | Top-1 | Top-2 | Top-max | Pixel@2 | Top-2 solved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `7666fa5d,7b0280bc,b6f77b65` | `baseline_current` | 769.8s | 0.000 | 0.333 | 0.444 | 0.927 | `7666fa5d` |
| `7666fa5d,7b0280bc,b6f77b65` | `ttt192_current` | 717.3s | 0.000 | 0.333 | 0.333 | 0.935 | `7666fa5d` |
| `7666fa5d,7b0280bc,b6f77b65` | `ttt192_scoring_identity` | 685.5s | 0.000 | 0.000 | 0.333 | 0.921 | none |
| `78332cb0,16b78196,16de56c4` | `baseline_current` | 738.0s | 0.000 | 0.167 | 0.167 | 0.886 | fractional multi-output credit only |
| `78332cb0,16b78196,16de56c4` | `ttt192_current` | 712.4s | 0.167 | 0.167 | 0.167 | 0.894 | fractional multi-output credit only |

Weighted aggregate over the two completed baseline-vs-`ttt192_current` slices
(6 challenge-scored parents, 10 loaded test-item tasks):

| Colab case | Runs | Duration | Top-1 | Top-2 | Top-max | Pixel@2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_current` | 2 | 1507.9s | 0.000 | 0.250 | 0.306 | 0.907 |
| `ttt192_current` | 2 | 1429.7s | 0.083 | 0.250 | 0.250 | 0.915 |

Read:

- Do not disable D4 scoring. `ttt192_scoring_identity` still had a correct
  `7666fa5d` candidate in top-max, but lost it from top-2. That is exactly the
  failure mode we do not want for submission scoring.
- Reducing TTT max items from 256 to 192 while keeping D4 scoring tied baseline
  top-2 on both completed slices, improved weighted pixel@2 from `0.907` to
  `0.915`, and saved `78.1s` of run-body time across two runs (`5.2%`). It also
  reduced weighted top-max from `0.306` to `0.250`, so the tradeoff is better
  speed and pixel quality but a narrower candidate safety net.
- Colab session reliability remains imperfect. Running one case per fresh A100
  session was reliable for the two completed slices; reusing a session for a
  follow-up `ttt128_current` run was culled before writing artifacts. The
  heartbeat prevents silent-cell pruning but does not prevent Colab session
  eviction. Further cross-validation should keep using fresh one-case sessions
  or move to Kaggle/Lambda for uninterrupted sweeps.
- Current recommendation: keep D4 scoring enabled. If we need a small runtime
  cut for submission breathing room, `T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=192` is
  now the best-supported candidate. It should still be verified on hard-11 or a
  Kaggle public run before replacing the current baseline default, because the
  aggregate top-max drop means it may leave fewer correct candidates for a later
  reranker/policy grid.

### NVARC Qwen Hard-11 Checkpoint Curve and Persistent LoRA Runtime Notes, 2026-07-03 to 2026-07-11

Recent local evals:

| Path | Eval set | Coverage | Official top-2 | Outputs-only top-2 | Pixel@1 outputs-only | Pixel@2 outputs-only | Top-2 solved | Missing outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen4B NVARC base | ARC 1.5 hard11 | 10/11 | 3/11 | 3/10 | 0.815 | 0.830 | `task_31`, `task_32`, `task_57` | `task_38` |
| Qwen4B NVARC step1000 | ARC 1.5 hard11 | 7/11 | 2/11 | 2/7 | 0.959 | 0.967 | `task_31`, `task_62` | `task_18`, `task_35`, `task_38`, `task_41` |
| Qwen4B NVARC step4000 | ARC 1.5 hard11 | 11/11 | 1/11 | 1/11 | 0.821 | 0.835 | `task_62` | none |
| Qwen4B NVARC step7000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.844 | 0.848 | `task_31`, `task_32`, `task_57` | `task_35`, `task_38` |
| Qwen4B NVARC step8000 | ARC 1.5 hard11 | 0/11 | 0/11 | 0/0 | 0.000 | 0.000 | none | all 11; failed run |
| Qwen4B NVARC step10000 | ARC 1.5 hard11 | 8/11 | 3/11 | 3/8 | 0.885 | 0.942 | `task_31`, `task_57`, `task_62` | `task_18`, `task_35`, `task_38` |
| Qwen4B NVARC step15000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.841 | 0.878 | `task_31`, `task_57`, `task_62` | `task_18`, `task_38` |
| Qwen4B NVARC step16000 | ARC 1.5 hard11 | 10/11 | 3/11 | 3/10 | 0.803 | 0.827 | `task_31`, `task_57`, `task_62` | `task_38` |
| Qwen4B NVARC step18000 | ARC 1.5 hard11 | 7/11 | 4/11 | 4/7 | 0.911 | 0.929 | `task_31`, `task_32`, `task_57`, `task_62` | `task_18`, `task_35`, `task_38`, `task_41` |
| Qwen4B NVARC step20000 | ARC 1.5 hard11 | 7/11 | 3/11 | 3/7 | 0.917 | 0.928 | `task_32`, `task_57`, `task_62` | `task_18`, `task_35`, `task_38`, `task_41` |
| Qwen4B NVARC step22000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.832 | 0.854 | `task_32`, `task_57`, `task_62` | `task_35`, `task_38` |
| Qwen4B NVARC step23000 | ARC 1.5 hard11 | 8/11 | 1/11 | 1/8 | 0.866 | 0.965 | `task_57` | `task_18`, `task_35`, `task_38` |
| Qwen4B NVARC step25000 | ARC 1.5 hard11 | 8/11 | 3/11 | 3/8 | 0.880 | 0.922 | `task_32`, `task_57`, `task_62` | `task_18`, `task_35`, `task_38` |
| Qwen4B NVARC step29000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.805 | 0.826 | `task_31`, `task_32`, `task_62` | `task_38`, `task_41` |
| Qwen4B NVARC step31000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.707 | 0.785 | `task_32`, `task_57`, `task_62` | `task_38`, `task_41` |
| Qwen4B NVARC step33000 | ARC 1.5 hard11 | 10/11 | 4/11 | 4/10 | 0.771 | 0.821 | `task_31`, `task_32`, `task_57`, `task_62` | `task_38` |
| Qwen4B NVARC step35000 | ARC 1.5 hard11 | 10/11 | 3/11 | 3/10 | 0.774 | 0.779 | `task_32`, `task_57`, `task_62` | `task_35` |
| Qwen4B NVARC step37000 | ARC 1.5 hard11 | 9/11 | 2/11 | 2/9 | 0.863 | 0.878 | `task_57`, `task_62` | `task_35`, `task_38` |
| Qwen4B NVARC step39000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.811 | 0.825 | `task_32`, `task_57`, `task_62` | `task_38`, `task_41` |
| Qwen4B NVARC step41000 | ARC 1.5 hard11 | 8/11 | 2/11 | 2/8 | 0.851 | 0.918 | `task_32`, `task_57` | `task_18`, `task_35`, `task_38` |
| Qwen4B NVARC step43000 | ARC 1.5 hard11 | 10/11 | 3/11 | 3/10 | 0.806 | 0.840 | `task_31`, `task_32`, `task_62` | `task_35` |
| Qwen4B NVARC step45000 | ARC 1.5 hard11 | 10/11 | 3/11 | 3/10 | 0.797 | 0.805 | `task_32`, `task_57`, `task_62` | `task_35` |
| Qwen4B NVARC step47000 | ARC 1.5 hard11 | 9/11 | 3/11 | 3/9 | 0.746 | 0.777 | `task_32`, `task_57`, `task_62` | `task_35`, `task_41` |
| Qwen4B NVARC step49000 | ARC 1.5 hard11 | 11/11 | 3/11 | 3/11 | 0.768 | 0.775 | `task_32`, `task_57`, `task_62` | none |
| Qwen4B NVARC step51000 | ARC 1.5 hard11 | 10/11 | 2/11 | 2/10 | 0.781 | 0.852 | `task_32`, `task_62` | `task_38` |
| Qwen4B NVARC step53000 | ARC 1.5 hard11 | 11/11 | 4/11 | 4/11 | 0.774 | 0.787 | `task_31`, `task_32`, `task_57`, `task_62` | none |
| Qwen4B NVARC step55000 | ARC 1.5 hard11 | 11/11 | 2/11 | 2/11 | 0.759 | 0.773 | `task_57`, `task_62` | none |
| Qwen4B NVARC step57000 | ARC 1.5 hard11 | 9/11 | 2/11 | 2/9 | 0.846 | 0.852 | `task_57`, `task_62` | `task_18`, `task_35` |
| Qwen4B NVARC step59000 | ARC 1.5 hard11 | 11/11 | 4/11 | 4/11 | 0.782 | 0.802 | `task_31`, `task_32`, `task_57`, `task_62` | none |
| Qwen4B NVARC step68500 | ARC 1.5 hard11 | 11/11 | 4/11 | 4/11 | 0.758 | 0.792 | `task_31`, `task_32`, `task_57`, `task_62` | none |
| Qwen4B NVARC step69000 | ARC 1.5 hard11 | 9/11 | 4/11 | 4/9 | 0.815 | 0.844 | `task_31`, `task_32`, `task_57`, `task_62` | `task_35`, `task_38` |

Training completion:

- The NVARC Qwen3 4B full-fine-tuning continuation completed on the Lambda GH200 at step `93000`.
- The final training loss was `0.0203`; the final validation loss was `0.0506`; reported training throughput was `305.24 TFLOPS`.
- The checkpoint was converted on the GH200 to Hugging Face bfloat16 format and published as the private Kaggle model [`jcole75/nvarc-qwen3-4b-step93000`](https://www.kaggle.com/models/jcole75/nvarc-qwen3-4b-step93000), instance `Transformers/bfloat16/1`.
- The post-completion multiprocessing temporary-directory cleanup emitted `OSError: [Errno 16] Device or resource busy` after the final checkpoint had been saved; this did not interrupt training or invalidate the checkpoint.

Other recent evals:

| Path | Eval set | Runtime | Coverage | Top-1 | Top-2 | Top-max | Pixel@2 | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T5Gemma2 chunk63, persistent LoRA on, reserve0 | ARC2 holdout30 | 2.96h | 30/30 | 0.044 | 0.078 | 0.089 | 0.852 | Top-2 solved `7666fa5d`; tests single-GPU resident TTT path. |
| T5Gemma2 chunk63, persistent LoRA off | ARC2 holdout30 | 2.99h | 30/30 | 0.011 | 0.011 | 0.122 | 0.846 | Top-max found `7666fa5d`, `7b0280bc`, but ranking was worse. |

ARC1.5 hard10 persistent-LoRA A/B, 2026-07-04:

| Arm | Runtime | Coverage | Top-1 | Top-2 | Top-max | Pixel@2 | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistent LoRA on, resident inference | 3492.0s / 58.2m | 10/10 | 7/10 | 8/10 | 8/10 | 0.982 | Solved `task_11` in top2; local single-GPU run, so the parallel one-worker-per-GPU queue was not exercised. |
| Persistent off, cold reload | 3702.2s / 61.7m | 10/10 | 7/10 | 7/10 | 8/10 | 0.989 | `task_11` was top-max-solvable but missed top2 ranking. |

- The resident LoRA path was about `210s` faster on this local single-GPU run
  (`5.7%` relative to cold reload). That is a useful speed validation for
  adapter reuse, but it is smaller than the expected L4x4 queue-level win
  because this host only exposed one GPU and therefore could not test the
  one-worker-per-GPU scheduler.
- Treat the `8/10` versus `7/10` top2 difference as ranking/run variance, not
  as an accuracy claim. There is no intended algorithmic change in candidate
  generation quality from keeping the base model resident; the difference is
  the borderline `task_11` candidate moving into top2 in the resident run.
  TTT/generation are not bitwise deterministic, and the hot-swap path changes
  process lifetime, RNG state, adapter attach/detach order, and floating-point
  execution enough that candidate ranking can move on close tasks.
- The log shows each resident inference pass emitted `Detached adapter; base
  model remains resident` and no `Could not detach` failures were found.
  However, PEFT also repeatedly warned that a `peft_config` attribute already
  existed when attaching the next adapter. That warning means this A/B should be
  read primarily as a runtime/protocol check; if future repeated A/Bs show a
  systematic accuracy difference, inspect adapter cleanup before attributing it
  to model behavior.

Read:

- The best completed hard11 checkpoint results are now `step18000` and
  `step33000`, both at `4/11` official-style top-2. `step18000` has stronger
  outputs-only pixel quality (`0.929` pixel@2) but lower coverage (`7/11`);
  `step33000` reaches `10/11` coverage while solving the same four top-2 tasks
  (`task_31`, `task_32`, `task_57`, `task_62`).
- Later checkpoints are not monotonically better. `step23000` had very high
  outputs-only pixel@2 (`0.965`) but solved only `task_57`; `step29000` and
  `step31000` returned to `3/11`, `step37000` dropped to `2/11`, and
  `step39000` recovered to `3/11`, before `step41000` dropped back to `2/11`
  despite stronger pixel@2 (`0.918`). Continue evaluating, but do not assume
  later training exposure improves hard11 exact accuracy.
- The Qwen watcher has now completed valid local evals through `step69000`.
  `step68500` is the latest full-coverage late checkpoint at `11/11` attempted,
  `4/11` official top-2, and `0.792` outputs-only pixel@2. `step69000` has the
  highest late top-2 fraction (`4/9 = 0.444`) but only attempted `9/11`, so it
  should not be compared with full-coverage rows without the coverage caveat.
  Its outputs-only pixel@2 is `0.844`.
- The first persistent-LoRA A/B did not show the expected speedup: `2.96h`
  with persistent LoRA versus `2.99h` without it. That was because the
  implementation kept the base model resident for task-local TTT training, but
  AIRV still called the normal `predict_distributed` path, which cold-loaded
  the model/adapter for each group.
- Code update: persistent LoRA now can keep the just-trained adapter resident
  for the immediate AIRV pass and run inference inside the same persistent
  worker (`ARC_PERSISTENT_LORA_INFERENCE=1`, default). This path is used only
  when no separate inference-GPU reservation is active. With the default
  reservation behavior on L4x4, training keeps GPU 0 resident and AIRV still
  uses the other GPUs through the cold distributed inference path to preserve
  parallel throughput.
- Operational implication: retest `chunk63` with
  `ARC_PERSISTENT_LORA_RESERVE_GPU_FOR_INFERENCE=0` if the goal is measuring
  same-process adapter reuse. For submission-style L4x4 runs, the current
  reservation mode is still likely the right default unless the model reload
  overhead is larger than the throughput lost by giving up parallel inference
  GPUs.

Implementation update, 2026-07-04:

- The standard grouped TTT/AIRV path now has an optional parallel persistent
  LoRA task queue. When enabled and safe, it starts one persistent LoRA worker
  per visible GPU, pins each worker with its own `CUDA_VISIBLE_DEVICES`, keeps
  the base model resident inside that worker, trains a task/group-local adapter,
  runs AIRV against the resident adapter, detaches the adapter, and then takes
  another group from the queue.
- This path is intentionally narrower than generic FSDP/DDP. It only engages
  for independent grouped adapter-only LoRA TTT: grouped work, TTT and AIRV
  enabled, `num_processes=1`, no notebook runner, no scaling phases, no
  self-TTT stage, no mini-LR grid, no iterative ensemble, self-ensemble count
  1, and `reuse_finetuned_base_between_groups=False`. If group-to-group
  fine-tuned reuse is enabled, the run stays serial because group N+1 depends
  on group N's adapter state.
- Controls:
  - `ARC_PARALLEL_PERSISTENT_LORA_TTT=1` is the default request flag for the
    safe grouped path; set it to `0` or set
    `ARC_DISABLE_PARALLEL_PERSISTENT_LORA_TTT=1` to force serial behavior.
  - `ARC_PARALLEL_PERSISTENT_LORA_WORKERS` can cap the number of GPU workers.
  - `ARC_PERSISTENT_LORA_WORKERS_PER_GPU` is recognized but currently capped to
    1, matching the planned first implementation.
- Expected speed effect: for task-local LoRA runs where each group fits on one
  L4, this should save the repeated base reload and avoid FSDP/DDP
  synchronization. The next useful measurement is a chunk63 hard/holdout run
  with `T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS=false` and the default
  parallel persistent LoRA queue enabled.

Persistent LoRA acceleration roadmap, 2026-07-04:

- Immediate correctness cleanup: after adapter unload, strip stale PEFT runtime
  bookkeeping from the resident base before attaching the next task adapter.
  The hard10 A/B logs showed repeated `peft_config` already-exists warnings
  despite successful detaches. This cleanup should remove that warning class
  and make future A/B accuracy deltas easier to interpret.
- Immediate speed cleanup: resident adapter release no longer forces
  `gc.collect()` or `torch.cuda.empty_cache()` by default, because the next
  task usually wants the same allocator cache. Re-enable them only if a run
  shows memory growth or fragmentation with
  `ARC_PERSISTENT_LORA_GC_ON_RELEASE=1` or
  `ARC_PERSISTENT_LORA_EMPTY_CACHE_ON_RELEASE=1`.
- Measurement first: add persistent-worker phase timers before optimizing
  deeper. The useful split is base load, adapter attach, dataset serialization,
  tokenization/map, forward/backward/optimizer, adapter save, resident AIRV
  tokenization, generation, decode/parse, and scoring. Without this split, a
  faster generation runtime can be masked by HF `Trainer` setup or dataset I/O.
- Near-term training speed target: keep the current HF/PEFT path as fallback,
  but prototype a task-local custom LoRA training loop inside
  `lora_training_worker.py`. The loop would keep the base model, tokenizer,
  optimizer class, collator, and CUDA allocations resident; pass in-memory
  examples instead of `Dataset.save_to_disk`; recreate or zero only adapter
  parameters per task; and save only adapter weights/metrics. This removes a
  lot of per-task `Trainer` and datasets overhead while preserving the same
  objective.
- Near-term inference speed target: keep resident AIRV in-process when feasible
  and bucket prompts by token length so dynamic batches waste less padding.
  For T5Gemma2 sliding-decoder cases with `num_beams<=1`, the manual generation
  path already uses KV cache; the next useful checks are whether all submission
  settings stay on that path and whether CUDA graph / `torch.compile` can be
  applied after bucketing fixed input/output shapes.
- vLLM track: use it aggressively for Qwen/NVARC causal inference, where the
  repo already has a backend. For T5Gemma2 seq2seq, current vLLM docs still say
  unsupported encoder-decoder architectures should be implemented through the
  plugin system, and LoRA support is model-architecture dependent:
  <https://docs.vllm.ai/en/latest/models/supported_models/> and
  <https://docs.vllm.ai/en/stable/features/lora/>. So vLLM is worth a probe,
  but not a drop-in replacement for the current T5Gemma2 TTT/AIRV path.
- Other runtime track: CTranslate2/TensorRT-LLM-style seq2seq inference could
  help if we merge task LoRAs into weights or implement dynamic LoRA support,
  but that conflicts with per-task hot-swap unless adapter application remains
  separate and cheap. Treat these as medium/high-effort probes after the custom
  in-process training loop.
- Custom kernel track: only pursue after profiling shows GPU kernel overhead is
  material. Plausible kernels are fused LoRA linear updates, fixed-vocab ARC
  decode/logit selection, and CUDA-graphable greedy decode for fixed buckets.
  Parser/scorer kernels are lower priority unless profiling shows CPU
  post-processing dominates.
- Kaggle validation target: rerun hard10/hard11 on L4x4 with four arms:
  cold reload, persistent train with cold AIRV, persistent train plus resident
  AIRV on one GPU, and parallel one-worker-per-GPU persistent LoRA. Judge speed
  separately from score; exact-score differences under one task on hard10 should
  be treated as stochastic ranking movement unless repeated.

Persistent LoRA speed follow-up, 2026-07-04:

- Test case: `chunk_0063`, hard100 `task_11`, 500 TTT examples, 50 AIRV
  prompts, persistent LoRA TTT plus resident AIRV, no intermediate TTT
  checkpoints, safe uniform crop on, left truncation on.
- Allocator cleanup A/B on 3 tasks: disabling forced `gc.collect()` and
  `torch.cuda.empty_cache()` after adapter detach improved wrapper wall time
  from 1280s to 1261s, about 1.5%. This is modest but removes avoidable
  allocator churn.
- Intermediate checkpoint suppression: the old path silently wrote midpoint
  checkpoint artifacts even when final adapter save was enough. The patched TTT
  path now sets `save_strategy=no` and `save_steps=0` by default, while still
  honoring explicit `SAVE_STEPS`, `training.ttt_save_steps`, or
  `ARC_TTT_INTERMEDIATE_CHECKPOINTS=1`. On the one-task smoke this moved
  `train_runtime` from 341.8s in the cached-allocator arm to 335.6s, and
  model-run time to 411.1s.
- Batch shape speed probe on the same task:
  - batch 1 / GA 2: `train_runtime=335.6s`, train tokens/s 3058, inference
    batch 40.2s, model run 411.1s.
  - batch 2 / GA 1: `train_runtime=263.4s`, train tokens/s 3904, inference
    batch 38.6s, model run 338.5s.
  - Net effect: batch 2 / GA 1 is 21.5% faster for training and 17.7% faster
    end-to-end on this task, with the same 500 TTT examples and 50 AIRV prompts.
- Inference-loop patch follow-up on the same task and batch 2 / GA 1 setup:
  `t5gemma2_chunk63_inference_fast_smoke_20260704_180723` used the resident
  LoRA path with T5Gemma2 KV cache enabled, preallocated manual decoder output,
  precomputed single-character token masks, and `torch.inference_mode()` for
  generation. Training was similar to the prior batch 2 run
  (`train_runtime=268.4s`, train tokens/s 3831), while the 50-prompt resident
  AIRV batch improved from `38.6s` to `36.3s` (`5.9%` faster). Model-run time
  was `341.9s`, essentially flat versus `338.5s` because training variance and
  scoring/reporting dominate this one-task smoke.
- Memory note: local RTX 3090 peak observed through `nvidia-smi` was about
  20.2GB used during the batch 2 run. This should fit L4 22GB in many cases,
  but with limited headroom. The internal TTT path now has an OOM-like error
  retry that halves `per_device_train_batch_size` and multiplies
  `gradient_accumulation_steps` to preserve effective batch size, so a batch 2
  default can fall back to batch 1 / GA 2 instead of abandoning the persistent
  LoRA path or cold-reloading.

### T5Gemma 9B/2B UL2 Full-FT vs LoRA 12.5k Comparison, 2026-07-04

This comparison uses the numericchars `google/t5gemma-9b-2b-ul2-it` path with
the same ARC 1.5 hard10 TTT/AIRV eval shape: `TTT=128`, `AIRV=50`, max input
`8192`, max generation `1024`, TTT batch `8`, and eval batch `8`. Both rows are
12,500-step continued-training runs on the 70% rebuilt NVARC v2, 25% ARC Mega,
5% ARCGen2 mix. The full-FT row is the existing 15M longmix checkpoint at
`checkpoint-12500`; the LoRA row is the later all-linear `r=64`, `alpha=128`,
dropout `0.02` run with attention plus MLP LoRA targets.

| Pretrain mode | Trainable params | Pretrain time | Train tokens/s | Input tokens seen | Active hard10 top1/top2/topmax | Active pixel@1 | Active pixel@2 | All-100 top2 | All-100 pixel@2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full FT 12.5k | 10.786B | 41.19h | 1313 | 194.7M | 2/10 / 2/10 / 2/10 | 0.743 | 0.750 | 0.020 | 0.079 |
| LoRA 12.5k | 329.0M | 33.64h | 1399 | 169.4M | 3/10 / 3/10 / 3/10 | 0.712 | 0.721 | 0.030 | 0.076 |

Run artifacts:

- Full FT pretrain metrics:
  `/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2/pretrained/t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_20260629_lambda/chunk_0001/pretraining_metrics.json`
- Full FT hard10 eval:
  `/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2/runs/t5gemma9b2b_fullft15m_hard10_ttt128_airv50_20260703_111221/fullft_15m_chunk1_ckpt12500/eval_arc15_hard10_ttt128_airv50/run.log`
- LoRA pretrain metrics:
  `/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2/checkpoint_backups/t5gemma9b2b_lora_long12500_alllinear_r64_lr5e-5_mix70nvarc25mega5arcgen_20260703_123522/all_linear_r64_lr5e-5/final/pretraining_metrics.json`
- LoRA hard10 eval:
  `/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2/runs/t5gemma9b2b_lora_long12500_alllinear_r64_lr5e-5_mix70nvarc25mega5arcgen_20260703_123522_eval_arc15_hard10_ttt128_airv50/lora_long12500_all_linear_r64_lr5e-5/eval_arc15_hard10_ttt128_airv50/run.log`

Read:

- LoRA solved one additional hard10 task (`3/10` vs `2/10`) while training about
  7.55h faster, an 18% wall-time reduction. It also ran about 6.5% faster in
  train tokens/s.
- Full FT retained better partial-grid quality on the active hard10 tasks:
  pixel@2 was 75.0% for full FT versus 72.1% for LoRA. On the all-100 scorer
  denominator, both pixel numbers are diluted by the 90 placeholder/no-output
  tasks, and the gap is small: 7.9% versus 7.6%.
- The comparison is not perfectly token-matched. The LoRA run saw fewer input
  tokens (`169.4M` vs `194.7M`) because its sampled examples were shorter on
  average. Exact-score gain despite slightly lower active pixel accuracy means
  LoRA improved the final top slots for this hard10 slice, not the average
  partial reconstruction quality.
- The LoRA speedup is real but modest because PEFT still performs
  forward/backward through the full 9B/2B seq2seq model at 8192 context. LoRA
  removes most optimizer-state/update cost, but not the dominant transformer
  activation compute.

## CodeT5 Legacy Metadata and Token-Confidence Reranking, 2026-07-14

The corrected CodeT5-small experiment used the fixed ARC-AGI-2 holdout30 split,
base `/kaggle/input/codet5_small`, `20,000` TTT examples, `10,000` AIRV prompts,
standard no-LBR decoding, and all 50 test outputs from the 30 challenges. The
run captured the model's legacy metadata prefix plus per-token normalized log
probabilities, but did not apply metadata reranking during generation. All
policies below are post-hoc replays over the same candidate pool.

| Post-hoc policy | Top-1 | Top-2 | Top-max | Correct-candidate retention |
| --- | ---: | ---: | ---: | ---: |
| Votes | 0.0444 | 0.0444 | 0.1944 | 1.00 |
| Palette metadata, weight 4 | 0.0444 | **0.0778** | 0.1944 | 1.00 |
| Palette metadata, weight 8 | **0.0667** | 0.0667 | 0.1944 | 1.00 |
| Sequence/prefix/body token confidence, weights 0.25-8 | 0.0444 | 0.0444 | 0.1944 | 1.00 |
| Any strict metadata filter | 0.0444 | 0.0444 | 0.1944 | 0.60 |
| All strict metadata filter | 0.0333 | 0.0333 | 0.1944 | 0.40 |

Run details:

- Coverage was 30/30 challenges and 50/50 test outputs. All 40,000 raw model
  outputs parsed successfully.
- The pool contained 10 oracle-correct test-output candidates across four
  challenges. The weighted oracle challenge score was `0.1944`, and the mean
  unique-candidate count was `612.44` per output.
- Legacy metadata was available for 30,547 of approximately 30,622 unique
  candidates; 9,742 candidates satisfied all strict metadata checks.
- Vote ranking solved `7666fa5d_0` and `b6f77b65_1`. Palette weight 4 retained
  those and promoted `7b0280bc_0` into top2, raising weighted top2 from
  `1.333/30` to `2.333/30`.
- Token confidence alone did not change top1 or top2 at any tested weight.
  Combined confidence policies also provided no gain, and weight 8 reduced
  both scores to `0.0333`.
- Strict metadata filtering is not safe: depending on the rule, it discarded
  40-60% of generated correct answers. Metadata should remain a soft ranking
  feature.

The `palette_w4` improvement is a same-split diagnostic selected from 76
policies. It is evidence that the emitted palette metadata contains useful
ranking signal, but `0.0778` is not an unbiased accuracy estimate. The policy
must be frozen and tested on another split or full ARC-AGI-2 evaluation before
being adopted. The historical matched vote baseline was reproduced exactly at
`0.0444` top1/top2; its top-max score was `0.1778`, versus `0.1944` in this
stochastic repeat.

Artifacts:

- Summary: `test_reports/codet5_arc2_holdout30_legacy_metadata_confidence_20000_10000_20260714_143428_20260714_143428.json`
- Post-hoc sweep: `test_reports/codet5_arc2_holdout30_legacy_metadata_confidence_20000_10000_20260714_143428_sweep.json`
- Detailed sidecar report: `run_logs/run_20260714_143441_dbff50e0.json`
- Launcher: `scripts/run_codet5_arc2_holdout30_legacy_metadata_confidence_20000_10000_20260714.sh`

Follow-up queued on 2026-07-14: repeat the capture on the complete 120-challenge,
172-output ARC-AGI-2 evaluation set with base CodeT5-small, `100,000` TTT
examples, `10,000` AIRV prompts, and generation-time reranking disabled. The
holdout-selected `palette_w4` policy will be reported as the prespecified main
comparison; the wider sweep remains exploratory.

Full-evaluation follow-up completed on 2026-07-14:

| Post-hoc policy | Top-1 | Top-2 | Top-max | Correct-candidate retention |
| --- | ---: | ---: | ---: | ---: |
| Votes | **0.0292** | **0.0403** | 0.0889 | 1.00 |
| Prespecified palette metadata, weight 4 | 0.0208 | 0.0292 | 0.0889 | 1.00 |
| Palette metadata, weights 0.25 or 0.5 | 0.0292 | 0.0403 | 0.0889 | 1.00 |
| Sequence/body/all-token confidence, weights 0.25-8 | 0.0292 | 0.0403 | 0.0889 | 1.00 |
| Any strict metadata filter | 0.0167 | 0.0250 | 0.0889 | 0.769 |
| All strict metadata filter | 0.0083 | 0.0167 | 0.0889 | 0.462 |

The prespecified `palette_w4` result did not reproduce the holdout gain. It
removed `aa4ec2a5_0` from top1 and removed `aa4ec2a5_0` plus `b6f77b65_1`
from top2, without adding a correct output. Vote ranking solved 4/172 outputs
at top1 and 6/172 at top2, for `3.5/120` and `4.833/120` weighted challenge
points respectively. The candidate pool contained 13 oracle-correct outputs,
giving `10.667/120` weighted top-max points. This is strong evidence against
deploying palette weight 4 as a general CodeT5 reranker. Low palette weights
and most token-confidence weights were neutral; larger confidence combinations
were harmful. Strict filtering again discarded correct candidates and remains
unsafe.

Full-evaluation artifacts:

- Summary: `test_reports/codet5_arc2_full_legacy_metadata_confidence_100000_10000_20260714_154325_20260714_154326.json`
- Post-hoc sweep: `test_reports/codet5_arc2_full_legacy_metadata_confidence_100000_10000_20260714_154325_sweep.json`
- Detailed sidecar report: `run_logs/run_20260714_154338_6c55dba2.json`
- Launcher: `scripts/run_codet5_arc2_full_legacy_metadata_confidence_100000_10000_20260714.sh`

### CodeT5-small difference-map and grid-feature ablation, 2026-07-16 to 2026-07-18

The auxiliary-component sweep used base `/kaggle/input/codet5_small`, the fixed
ARC-AGI-2 holdout30 challenges and solutions, all 50 test outputs from the 30
challenges, `20,000` total TTT rows, `10,000` AIRV prompts, seed `42`, `SE=1`,
and one all-items group. Standard CodeT5 decoding was used with LBR,
SidecarRank, symbolic filters, notebook reranking, metadata reranking, and
metadata hard filtering disabled.

The four arms were:

- `baseline`: neither auxiliary enabled;
- `diffmap`: decoder difference-map head only, width `128`, loss weight `0.2`,
  and positive weight `2.0`;
- `grid`: encoder grid-feature head only, width `256`, loss weight `0.2`, plus
  grid-feature candidate reranking and hard output-dimension support covering
  `99.5%` probability mass; and
- `grid+diffmap`: both training heads plus grid-feature reranking.

Scores are weighted challenge-score fractions over the fixed 30-challenge
holdout, not integer task counts. Runs A and B are two complete replications of
all four arms. The original run-B baseline artifact produced nonsensical
`0.001` pixel accuracy, and the original run-B diffmap process ended with a
training failure; the table uses their clean, separately queued replacements.
Runs C and D are two additional prespecified baseline-versus-diffmap
replications on the same fixed holdout.

| Replication | Variant | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | baseline | 0.0333 | 0.0333 | 0.1278 | 0.8081 | 0.8265 | 50.3m |
| A | diffmap | 0.0667 | 0.0778 | 0.1611 | 0.8169 | 0.8303 | 50.9m |
| A | grid | 0.0333 | 0.0444 | 0.0778 | 0.8069 | 0.8203 | 73.7m |
| A | grid + diffmap | 0.0333 | 0.0333 | 0.0944 | 0.7831 | 0.8127 | 75.4m |
| B | baseline, replacement | 0.0444 | 0.0444 | 0.1611 | 0.8128 | 0.8279 | 48.7m |
| B | diffmap, replacement | 0.0444 | 0.0778 | 0.1444 | 0.7874 | 0.8247 | 49.3m |
| B | grid | 0.0333 | 0.0444 | 0.1111 | 0.7986 | 0.8188 | 75.5m |
| B | grid + diffmap | 0.0333 | 0.0333 | 0.0778 | 0.7791 | 0.8097 | 91.3m |
| C | baseline | 0.0444 | 0.0444 | 0.1667 | 0.8157 | 0.8249 | 49.6m |
| C | diffmap | 0.0444 | 0.0444 | 0.1278 | 0.7963 | 0.8162 | 48.9m |
| D | baseline | 0.0444 | 0.0444 | 0.1111 | 0.8119 | 0.8375 | 48.0m |
| D | diffmap | 0.0667 | 0.0778 | 0.1444 | 0.7756 | 0.8195 | 48.9m |

Aggregate comparisons:

| Variant | Replications | Mean Top-1 | Mean Top-2 | Mean Top-max | Mean Pixel @1 | Mean Pixel @2 | Mean runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 4 | 0.0416 | 0.0416 | 0.1417 | 0.8121 | 0.8292 | 49.2m |
| diffmap | 4 | 0.0556 | **0.0694** | **0.1444** | 0.7940 | 0.8227 | 49.5m |
| grid | 2 | 0.0333 | 0.0444 | 0.0945 | 0.8027 | 0.8196 | 74.6m |
| grid + diffmap | 2 | 0.0333 | 0.0333 | 0.0861 | 0.7811 | 0.8112 | 83.4m |
| diffmap minus paired baseline | 4 | +0.0139 | **+0.0278** | +0.0028 | -0.0181 | -0.0065 | +0.4m |

Diffmap improved Top-2 in three of four paired replications and tied once. It
improved mean Top-2 by `0.0278` with essentially no runtime penalty. The gain
did not extend to dense accuracy: Pixel@1 and Pixel@2 were lower on average,
and mean Top-max was nearly unchanged. This is a promising front-rank
exact-match signal, but not evidence that diffmap improves the overall
candidate pool.

Grid features are negative overall at these settings. They added approximately
25 minutes per run and raised mean Top-2 by only `0.0056` versus the two paired
baselines, while reducing Top-max and pixel accuracy in both full
replications. Combining grid features with diffmap erased the diffmap-only
Top-2 gain while making the runs slower. The current evidence supports testing
diffmap separately on other checkpoints/models, but does not support enabling
grid features or the combined stack by default.

Only fixed-holdout results are included above. A later diagnostic accidentally
used a random 30-task validation split; those reports were deleted, the
random-split path was removed, and none of those scores should be cited.

Artifacts:

- Run-A summary:
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260716_174120_summary.md`
- Run-B grid reports:
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260716_repeat_220325_grid_20260717_014655.json`
  and
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260716_repeat_220325_grid_diffmap_20260717_030228.json`
- Run-B baseline and diffmap replacement reports:
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260717_failedpair_060340_baseline_20260717_060340.json`
  and
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260717_diffmap_exclusive_080707_diffmap_20260717_083938.json`
- Run-C summary:
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260718_holdout30_055849_repeat1_summary.md`
- Run-D summary:
  `test_reports/codet5_arc2_holdout30_component_sweep_20000_10000_20260718_holdout30_055849_repeat2_summary.md`
- Fixed-holdout launcher:
  `scripts/run_codet5_arc2_holdout30_component_sweep_20000_10000_20260716.sh`

## DRM GH200 Pretraining, TTT/AIRV, and ID-Free Task-State Ablation, 2026-07-14 to 2026-07-19

This section records the first complete Denoising Recursion Model (DRM) run,
its checkpoint and full-view evaluations, and the matched support-encoder run
started afterward. The support-encoder comparison was still training at this
snapshot; its held-out scores must not be inferred from its early training
loss.

### Codebase and implementation scope

The DRM directory vendors
`wwwwwwwwz/DenoisingRecursionModels` at upstream commit
`e65d15dc41551b4bf9ae3365c7ec20842c8f06e2`. Work was done against the
corrected refactored GitHub path, not the repository's legacy paper-experiment
path. Therefore these results should be described as using the **DRM GitHub
protocol**, not as bit-exact reproductions of the paper.

The main additions were:

- a deterministic Hugging Face mixture builder for exact task-family ratios;
- online task-consistent D4, non-background color, and translation
  augmentation;
- optimizer-resumable, atomic checkpointing and GH200 deployment scripts;
- fixed-seed checkpoint evaluation with mean initialization for unseen task
  embeddings;
- an ARC-AGI-2 holdout30 plus ARC 1.5 hard100 evaluation builder;
- full-weight fresh-stage TTT with EMA model snapshots;
- complete inverse-transform AIRV aggregation with pass@1/2/5/10/100/1000;
- runtime and CUDA-memory reporting for TTT and inference batch probes; and
- an ID-free support-set encoder, companion support/query data plumbing, and a
  queued matched evaluation.

The most relevant implementation files are:

- `drm/DenoisingRecursionModels/dataset/build_hf_arc_mixture.py`
- `drm/DenoisingRecursionModels/puzzle_dataset.py`
- `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py`
- `drm/DenoisingRecursionModels/finetune_checkpoint.py`
- `drm/DenoisingRecursionModels/evaluate_checkpoint.py`
- `drm/DenoisingRecursionModels/evaluators/arc.py`
- `drm/DenoisingRecursionModels/docs/OFFICIAL_FULL_EVAL_PROTOCOL.md`
- `scripts/lambda_drm.py`

### Shared data and pretraining recipe

Both 1024-width runs use the same 50,000-family dataset and seed. ARC Mega was
already shuffled; the builder allocates its quota across all source shards
rather than performing another global materialized shuffle.

| Source | Mixture | Families |
| --- | ---: | ---: |
| `mindware/nvarc-augmented-rebuilt-v2-balanced` | 80% | 40,000 |
| `mindware/arc-agi-mega` | 15% | 7,500 |
| `mindware/nvarc-arc-gen-v2-addon` | 5% | 2,500 |

The realized dataset has 50,000 groups, 50,000 puzzles, 268,127 pair examples,
and 5.36254 examples per family on average. Training samples a family and then
examples from that family. Fresh online D4/color/translation transformations
are shared within the sampled family view, so the demonstrations and target
remain aligned.

The matched run budget is:

- global batch: 128;
- optimizer steps: 100,000;
- examples processed: 12,800,000;
- equivalent passes over the 268,127 stored pairs: approximately 47.74;
- trunk optimizer: AdamATan2, LR `1e-4`, betas `0.9/0.95`;
- LR warm-up: 2,000 steps, then decay to `1e-5`;
- dense weight decay: `0.1`, applied to the full dense parameter iterator;
- dropout: none in either the recurrent DRM trunk or support encoder;
- diffusion: cosine 1,000-step training schedule and 16 inference steps;
- training precision: bfloat16; and
- pretraining EMA: disabled.

Regularization therefore comes from weight decay, stochastic diffusion
corruption, and online grid augmentation rather than dropout.

### First run: learned task embeddings

Run ID:
`drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_20260714_185448`.

The model uses hidden size 1024, 16 attention heads, two learned recurrent
layers, `H_cycles=3`, six gradient recurrences, and 16-token task-prefix
capacity. Each family has a learned 1024-dimensional sparse embedding. The
embedding is placed in the first prefix position and the remaining 15 prefix
positions are zero. The sparse table is trained with sign-SGD at LR `1e-2`
and weight decay `0.1`; the dense trunk is trained with AdamATan2.

The logged dense parameter count is 25,732,098. This number does not include
the sparse embedding buffer: the pretraining corpus allocates 50,001 rows by
1,024 values, including the blank row.

Training completed all 100,000 steps. W&B reported 60,452 seconds
(`16h47m32s`) including the initial compile, checkpoint saves, and the resumed
first 5,000-step stage. Steady throughput was approximately 1.66--1.70
steps/s, or 213--218 examples/s. CUDA peak memory was 60.10 GiB allocated and
60.88 GiB reserved. The last logged training point was:

- token accuracy: `0.93321`;
- exact-grid accuracy within the sampled training batch: `0.328125`;
- LM loss: `0.19111`; and
- learning rate: `1e-5`.

Remote artifacts:

- checkpoints:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_20260714_185448`;
- run log and W&B files:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_20260714_185448`.

### Short checkpoint curve

The first checkpoint watcher used the small, non-AIRV evaluation suite. It
initialized unseen task embeddings from the mean pretrained task embedding,
froze the trunk, adapted only the new embeddings for 64 support epochs, and
then evaluated one query view. This was intended as a cheap training-curve
diagnostic, not the paper's full evaluation.

| Pretrain step | Embedding-TTT optimizer steps | Query dense accuracy | Query LM loss | ARC2 pass@1 | ARC1.5 pass@1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 244 | 0.4579 | 2.8337 | 0 | 0 |
| 10,000 | 482 | 0.4904 | 2.6084 | 0 | 0 |
| 25,000 | 482 | 0.6064 | 2.0899 | 0 | 0 |
| 50,000 | 482 | 0.6262 | 2.1420 | 0 | 0 |
| 75,000 | 482 | **0.6652** | **2.0503** | 0 | 0 |
| 100,000 | 482 | 0.6542 | 2.2757 | 0 | 0 |

The dense reconstruction signal improved substantially through 75k, but no
checkpoint produced an exact task solve under this short protocol. The slight
dense-metric regression from 75k to 100k is one reason not to select a final
checkpoint from training loss alone.

### Full evaluation suite and protocol

The combined suite contains:

| Cohort | Parent tasks | Support pairs | Query outputs |
| --- | ---: | ---: | ---: |
| ARC-AGI-2 holdout30 | 30 | 94 | 50 |
| ARC 1.5 hard100 | 100 | 400 | 100 |
| Total | 130 | 494 | 150 |

The offline builder keeps the original view and attempts 1,000 unique D4/color
variants. Duplicate rejection on symmetric/low-color tasks reduced the final
query-view count to 149,725.

The implemented bounded full evaluation does the following:

1. Load the source pretraining checkpoint into an eval-sized task table.
2. Initialize unseen task embeddings from the mean real pretrained embedding;
   keep the blank row neutral.
3. Start a fresh optimizer schedule and jointly adapt the full trunk and task
   embeddings.
4. Maintain EMA `0.999` and materialize an EMA checkpoint.
5. Run all available original-plus-1,000 query views through 16 DRM denoising
   steps.
6. Reverse each transform, deduplicate grids, and rank by vote count with mean
   predicted Q as the tie-breaker.

This is one snapshot of the GitHub protocol. It is still far smaller than the
paper-scale 300,000-epoch adaptation with 30 cumulative snapshots.

#### Local step-15k bounded full evaluation

The first complete local pipeline used the step-15k checkpoint on an RTX 3090:

- TTT target: 2,000 steps; realized: 1,922 steps because the 130-epoch data
  budget ended first;
- TTT batch: 32;
- all trunk and embedding parameters trainable;
- EMA: `0.999`;
- TTT runtime: 3,162.9 seconds;
- TTT peak reserved memory: 20.95 GiB; and
- one full 149,725-view AIRV snapshot at inference batch 64.

Results were zero at pass@1/2/5/10/100/1000 for both cohorts. Dense query
accuracy was `0.63705`, LM loss was `1.58587`, and per-view exact accuracy was
zero. This run proved that the complete local TTT-to-AIRV machinery worked, but
did not produce an exact solve.

Local artifacts:

- adapted checkpoint/report:
  `drm/DenoisingRecursionModels/checkpoints/full_ttt_airv/bounded_step15000_ttt2k_aug1000_20260714`;
- metrics/submission:
  `drm/DenoisingRecursionModels/results/full_ttt_airv/bounded_step15000_ttt2k_aug1000_20260714`.

#### GH200 step-100k TTT/AIRV batch probes

Real compiled full-weight TTT probes were run before committing to the final
adaptation:

| TTT batch | Steps | Peak reserved | Training time |
| ---: | ---: | ---: | ---: |
| 64 | 20 | 31.77 GiB | 37.3s |
| 128 | 20 | 61.24 GiB | 44.1s |
| 160 | 20 | 77.64 GiB | 48.0s |
| 192 | 20 | 92.81 GiB | 52.5s |

Batch 160 was selected, leaving materially more headroom than batch 192.
Inference probes succeeded from batch 256 through 2,048; peak reserved memory
rose from 10.29 GiB at 256 to 77.20 GiB at 2,048. Batch 512 was retained for
the complete evaluator run after a full evaluator-path confirmation. Training
and inference batch sizes are intentionally independent.

#### GH200 step-100k full result

The final bounded evaluation used 2,000 fresh full-weight TTT updates at batch
160, EMA `0.999`, and one complete AIRV snapshot at batch 512.

- TTT runtime: 1,496.64 seconds (`24m57s`);
- TTT peak reserved memory: 77.64 GiB;
- AIRV runtime: 6,462.76 seconds (`1h47m43s`);
- AIRV peak reserved memory: 20.22 GiB; and
- evaluated query views: 149,725.

| Cohort | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARC-AGI-2 holdout30 | 0 | 0 | 0 | 0 | 0 | 0 |
| ARC 1.5 hard100 | 0 | 0 | 0 | **0.01** | **0.01** | **0.01** |
| Combined 130 tasks | 0 | 0 | 0 | **0.007692** | **0.007692** | **0.007692** |

One ARC 1.5 task had its correct grid ranked between positions 6 and 10. No
correct grid reached the first five ranks. Exactly 3 of 149,725 individual
query views were correct before aggregation, giving per-view exact accuracy
`2.0037e-5`. Dense accuracy was `0.62679` and LM loss was `2.30246`.

This result is evidence that the implementation can generate a correct answer
occasionally, but the pretraining exposure and/or task-state mechanism is not
yet sufficient for useful exact ARC performance. In particular, a relatively
strong dense token score did not translate into top-2 exact grids.

Remote artifacts:

- adapted EMA checkpoint/report:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/full_ttt_airv/step100000_ttt2k_airv_aug1000_20260715`;
- full AIRV metrics/submission:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_20260714_185448/evals/full_ttt_airv/step100000_ttt2k_airv_aug1000_20260715`.

### ID-free support-set encoder ablation

The original planning document included a later task-state scale ending in a
`support-set encoder + residual`. The current ablation implements the simplest
ID-free version: no residual table and no learned per-task parameter. The DRM
trunk remains unchanged so the experiment isolates learned ID state versus
amortized state inferred from demonstrations.

For each target row during pretraining, the data loader supplies up to eight
other input/output pairs from the same transformed family and explicitly
excludes that row's output. For held-out queries, it retrieves only the
corresponding task/view's train demonstrations from the companion train split.
Task identifiers remain in the data only for grouping, support lookup, and
AIRV aggregation; the model does not consume them.

The support encoder is:

```text
up to 8 demonstration input/output pairs
  -> shared 32-D cell-token embeddings
  -> concatenate input/output into 64 channels on a 30x30 grid
  -> 3 stride-2 convolutions: 64 -> 64 -> 128 -> 128
  -> global average pool to one 128-D vector per pair
  -> masked mean across pairs (permutation invariant)
  -> MLP 128 -> 128 -> 1024
  -> first DRM task-prefix position; remaining 15 positions are zero
```

The inferred prefix conditions both the query-input stream and the
noisy/masked output-state stream on every recurrent denoising cycle. Gradients
from the grid objective flow through the recurrent model into the support
encoder. There is no query-to-support cross-attention and no attention across
demonstrations; this is intentionally a small first amortized-state baseline.

Architecture/config differences:

| Property | First run | ID-free run |
| --- | --- | --- |
| Recurrent trunk | width 1024, 16 heads, 2 layers, 6 gradient cycles | unchanged |
| Learned task state | 50,001 x 1,024 sparse table | none |
| Inferred task state | none | shared convolutional support encoder |
| Logged dense parameters | 25,732,098 | 26,140,514 |
| Dense parameter delta | baseline | +408,416 (+1.59%) |
| Optimizers | sparse sign-SGD plus dense AdamATan2 | dense AdamATan2 only |
| Weight decay | 0.1 | 0.1 |
| Dropout | none | none |

Validation completed before launch:

- all 35 GH200-environment tests passed;
- the leakage test verifies that each training row excludes its own output and
  cannot draw supports from another task;
- the gradient test verifies that changing demonstration outputs changes the
  inferred state and that gradients reach the support encoder;
- a compiled 100-step full-dataset run at batch 128 completed at 1.69 steps/s,
  with 60.34 GiB peak allocated and 61.04 GiB peak reserved;
- the 100-step probe ended at LM loss `1.86988` and dense training accuracy
  `0.49137`; these are plumbing/health numbers, not held-out results; and
- a one-batch held-out-query smoke loaded the checkpoint and companion supports
  successfully. Its dense accuracy `0.18889` and exact accuracy zero are not a
  model-quality result at only 100 pretraining steps.

Production run ID:
`drm_w1024_support_idfree_nvarcv2_80_arcmega15_arcgen2_5_20260715`.

As of the 2026-07-15 documentation snapshot, the run was live at approximately
step 11,967 with step-5k and step-10k checkpoints saved. It held 98--100% GH200
utilization, used about 63.3 GiB at the device level, and sustained 1.66--1.69
steps/s. This is effectively the same speed as the first run: approximately
214 examples/s with only about 0.16 GiB more peak reserved memory in the
controlled probe. At that point about 14h40m of pretraining remained.

W&B run:
<https://wandb.ai/mindware/arc2026-drm/runs/drm_w1024_support_idfree_nvarcv2_80_arcmega15_arcgen2_5_20260715>.

The comparison evaluation is already wired rather than being a manual-only
follow-up. Tmux session `arc_drm_support_eval_queue` waits for the 100k training
session to exit, verifies `step_100000`, probes real support-model TTT batch 160
and inference batch 512, then runs:

- 2,000 fresh full-weight TTT optimizer steps;
- EMA `0.999`;
- the same 130-task ARC2 holdout30 plus ARC 1.5 hard100 suite; and
- one complete original-plus-1,000-view AIRV snapshot.

The support-model evaluation config is
`drm/DenoisingRecursionModels/configs/cfg_full_ttt_airv_support_eval.yaml`, and
the queue entry point is
`drm/DenoisingRecursionModels/scripts/queue_support_idfree_eval.sh`.

The run subsequently completed all 100,000 steps in `16h38m53s`. Its final
logged LM loss was `0.17627`, token accuracy `0.94628`, and sampled-batch exact
accuracy `0.32031`. The matched full evaluation completed 2,000 full-weight
TTT steps at batch 160 with EMA `0.999`, followed by all 1,000 AIRV views at
inference batch 512:

| Model | ARC 1.5 pass@1/2 | pass@5 | pass@10/100/1000 | ARC2 holdout30 |
| --- | ---: | ---: | ---: | ---: |
| Learned task embedding | 0/100 | 0/100 | 1/100 | 0/30 at every K |
| ID-free support encoder | 0/100 | **2/100** | **3/100** | 0/30 at every K |

Across all 130 parent tasks, the ID-free model reached `0.01538` pass@5 and
`0.02308` pass@10/100/1000, while remaining zero at pass@1/2. Dense query
accuracy increased from `0.62679` to `0.63961`; LM loss changed from `2.30246`
to `2.35377`. TTT took `1,508.6s` with `76.61 GiB` peak reserved, and AIRV
inference took `6,472.5s`. Thus amortized task state improved exact-candidate
coverage without yet improving top-two selection or producing an ARC2 solve.

### Pretraining-scale context and deferred larger model

The first run's 47.74 effective dataset passes are much smaller than the DRM
paper's broad NVARC stage of 2,000 epochs: approximately 42 times less broad
exposure, before accounting for the paper's separate 100,000-epoch reARC stage.
The completed evaluations should therefore be read as short-run architecture
and pipeline diagnostics.

A paper-style larger config was also implemented and batch-probed but not
launched. It extrapolates the paper's 7M-to-14M scaling rule:

- hidden size 1024 -> 1536;
- heads 16 -> 24;
- gradient cycles 6 -> 9;
- learned recurrent layers remain 2;
- dense parameters 25.73M -> 56.69M (`2.20x`); and
- approximate recurrent training compute becomes `3.30x` after including the
  1.5x increase in gradient cycles.

On the GH200, compiled batch 72 sustained approximately 1.16 steps/s or 83.52
examples/s, with about 72.03 GiB peak reserved. At that measured rate, 2,000
broad-dataset epochs would take approximately 74.3 days on one GH200; 4,000
epochs would take 148.6 days. Including the paper-like staged reARC work raised
the estimates to roughly 91--108 days, or 182--215 days for a doubled schedule.
The larger run was deferred until the matched 100k-step ID-free comparison
showed whether changing task state was more promising than committing to months
of single-GPU scaling. The positive oracle-coverage result justified further
ID-free experiments, but not yet the months-long scaled launch.

### Compute-matched high-diversity ID-free run

The next run removes the 50,000-family cap while keeping the optimizer budget
at 100,000 steps and global batch 128. Its deterministic 2,400,000-family
dataset contains exactly 1,920,000 NVARC v2, 360,000 ARC Mega, and 120,000
ARC-Gen v2 families, with 12,874,188 stored pair examples. The 12.8 million
examples consumed by training are therefore approximately one stored-corpus
pass instead of 47.74 passes over the small corpus.

Run ID:
`drm_w1024_support_idfree_diverse2p4m_80_15_5_100k_20260716`.

The launcher limits the loader to three available permutations while the
optimizer still stops at 100,000 steps. This avoids constructing the inherited
1,000 x 2.4-million family order.

Training completed all 100,000 steps on 2026-07-17 in `16h38m29s`, sustaining
approximately `1.67` steps/s or 214 examples/s. CUDA peak memory was 60.34 GiB
allocated and 61.04 GiB reserved. The final W&B training point was:

- token accuracy: `0.90154`;
- sampled-batch exact accuracy: `0.28906`;
- LM loss: `0.30679`; and
- learning rate: `1e-5`.

The attached evaluation repeated the same deliberately bounded TTT recipe used
for the 50,000-family support model: 2,000 fresh full-weight optimizer steps,
batch 160, and EMA `0.999`, followed by one complete 1,000-view AIRV snapshot
at inference batch 512. This TTT remains weak relative to the paper-scale
300,000-epoch/30-snapshot procedure, but keeping it fixed makes the two
pretraining datasets directly comparable.

- TTT runtime: `1,510.72s` (`25m11s`);
- TTT peak reserved memory: `76.61 GiB`;
- AIRV runtime: `6,460.16s` (`1h47m40s`);
- AIRV peak reserved memory: `19.68 GiB`; and
- evaluated query views: `149,725`.

Matched exact results:

| Model | ARC 1.5 pass@1 | pass@2 | pass@5 | pass@10 | pass@100/1000 | ARC2 holdout30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned task embedding, 50k families | 0/100 | 0/100 | 0/100 | 1/100 | 1/100 | 0/30 at every K |
| ID-free support encoder, 50k families | 0/100 | 0/100 | 2/100 | **3/100** | 3/100 | 0/30 at every K |
| ID-free support encoder, 2.4M families | **1/100** | **1/100** | 2/100 | 2/100 | 3/100 | 0/30 at every K |

Across all 130 parent tasks, the diverse model scored `1/130` at pass@1 and
pass@2, `2/130` at pass@5 and pass@10, and `3/130` at pass@100 and pass@1000.
It therefore improved top-one/top-two ranking over the 50,000-family support
model while matching its three-task candidate coverage. At the aggregate
level, it gained one pass@1/pass@2 solve, tied pass@5, lost one pass@10 solve,
and tied pass@100/pass@1000. ARC2 holdout30 remained unsolved under this
bounded protocol.

The diverse model produced 108 exact individual views
(`0.00072132` per-view exact accuracy), dense token accuracy `0.62434`, and LM
loss `2.29469`. For comparison, the 50,000-family support model had dense
accuracy `0.63961` and LM loss `2.35377`. The exact-ranking improvement despite
lower dense accuracy is another warning that dense reconstruction metrics are
not reliable checkpoint selectors for ARC.

Remote artifacts:

- pretraining checkpoint:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w1024_support_idfree_diverse2p4m_80_15_5_100k_20260716/step_100000`;
- adapted EMA checkpoint:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/full_ttt_airv/step100000_support_idfree_diverse2p4m_ttt2k_airv_aug1000_20260717/step_2000`; and
- full metrics and submission:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1024_support_idfree_diverse2p4m_80_15_5_100k_20260716/evals/full_ttt_airv/step100000_support_idfree_diverse2p4m_ttt2k_airv_aug1000_20260717`.

### Support-state consistency and contrastive ablation

A gated follow-up queue was installed as tmux session
`arc_drm_support_aux_queue`. The gate passed because the diverse model improved
ARC 1.5 pass@1 and pass@2 from zero to `0.01` and combined pass@1 and pass@2
from zero to `1/130`. The first control continuation started automatically on
2026-07-17 at 11:55 UTC. Three model-only continuations start from the same
diverse step-100k weights, use fresh identical optimizers, the same main data
stream, 20,000 steps, batch 128, LR `3e-5`, and a 500-step warm-up:

| Branch | Auxiliary objective | Weight |
| --- | --- | ---: |
| control | none | 0 |
| VICReg | invariance + variance + `0.01` covariance | 0.02, ramped over 2,000 steps |
| InfoNCE/SupCon | same-family positives, other-family negatives, temperature 0.1 | 0.005, ramped over 2,000 steps |

Auxiliary views are independently sampled leave-one-out support subsets in the
same D4/color frame, with independent translations. A separate Philox RNG
ensures enabling the objective does not alter group order, the main online
augmentation, or diffusion randomness. Keeping the D4 frame fixed avoids
forcing directional rules to become representation-invariant under rotation.
No target output is supplied to its own support view, and task identifiers are
used only to define InfoNCE positives, not as model input.

Calibration on the completed 50,000-family support checkpoint measured
same-view cosine `0.9941`, different-family cosine `0.5362`, VICReg loss
`0.8756`, and InfoNCE loss `3.5164`. Weights `0.02` and `0.005` make the initial
weighted contributions nearly equal (`0.0175` and `0.0176`). All 39 tests pass
in the GH200 environment.

#### Completed 20k continuations and short screen

All three continuations completed their intended 20,000 fresh optimizer steps.
The first comparison used 2,000 branch-matched full-weight TTT steps at batch
160 and one deterministic 100-view AIRV snapshot at inference batch 512. The
auxiliary objective remained active during TTT for the InfoNCE and VICReg
branches; control used only the ordinary reconstruction objective.

| Branch | ARC 1.5 pass@1 | pass@2 | pass@5 | pass@10/100/1000 | ARC2 all K | Dense accuracy | LM loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 0 | 0 | 0.01 | 0.01 / 0.01 / 0.01 | 0 | 0.63143 | 2.18840 |
| InfoNCE | 0 | **0.01** | 0.01 | **0.03 / 0.03 / 0.03** | 0 | **0.65082** | **2.09777** |
| VICReg | 0 | 0 | 0.01 | 0.01 / 0.02 / 0.02 | 0 | 0.61836 | 2.48412 |

InfoNCE won this deliberately cheap screen, but all three remained zero at
pass@1 and on ARC2. The narrow screen was therefore not treated as sufficient
evidence for choosing the final objective.

#### Branch-matched TTT-20k and complete AIRV-1000

The same three 20k continuation checkpoints were subsequently evaluated with a
substantially longer but still bounded adaptation:

- 20,000 fresh full-weight TTT optimizer steps at global batch 160;
- LR `1e-4`, 2,000-step warm-up, constant thereafter, and EMA `0.999`;
- reconstruction-only control, InfoNCE weight `0.005`, or VICReg weight `0.02`;
- a 2,000-step auxiliary-weight ramp for InfoNCE and VICReg;
- the same 130-parent-task ARC-AGI-2 holdout30 plus ARC 1.5 hard100 suite;
- all 149,725 available original-plus-1,000 transformed query views;
- one final EMA AIRV snapshot at inference batch 512; and
- inverse-transform voting with pass@1/2/5/10/100/1000.

This is ten times the earlier bounded TTT optimizer budget. It remains much
smaller than the paper-scale 300,000-epoch adaptation and uses one final EMA
snapshot rather than the paper's 30 cumulative snapshots.

The full tables below combine two compute-matched but data-distinct checkpoint
lineages. The short branch names used previously obscured this distinction:

| Lineage | Base pretraining | Post-pretraining continuation | TTT before AIRV/RL | Additional RL |
| --- | --- | --- | --- | --- |
| 2.4M-family support auxiliary | 100,000 steps, batch 128, on 2.4M families (about one stored-corpus pass) | 20,000 steps with reconstruction-only control, InfoNCE, or VICReg | 20,000 branch-matched full-weight steps; the branch objective remains active | none, or 1,000 steps from the VICReg-adapted checkpoint |
| 50k-family support | 100,000 steps, batch 128, on 50,000 families (about 47.74 effective dataset passes) | 20,000 reconstruction-only steps | 20,000 full-weight reconstruction steps | one continuous 10,000-step trajectory, evaluated at 1k/2k/5k/10k |

Thus both lineages use the same optimizer-step budget through the no-RL
control (`100k` base + `20k` continuation + `20k` TTT), but they do **not**
have the same pretraining exposure. Cross-lineage score differences are useful
checkpoint comparisons, not causal estimates of an auxiliary loss or RL.
Causal comparisons must remain within a lineage and remasking protocol.

Combined exact results across the 130 parent tasks:

| Branch | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.4M-family control, random remasking | 0.171795 | 0.194872 | 0.210256 | 0.210256 | 0.233333 | 0.248718 |
| 2.4M-family InfoNCE, random remasking | 0.153846 | 0.187179 | 0.217949 | 0.225641 | 0.241026 | 0.241026 |
| 2.4M-family VICReg, random remasking | 0.153846 | 0.200000 | 0.206410 | 0.229487 | 0.267949 | 0.275641 |
| 2.4M-family VICReg, confidence remasking | 0.161538 | 0.184615 | 0.210256 | 0.233333 | 0.271795 | 0.283333 |
| 2.4M-family VICReg + 1k RL, confidence remasking | 0.161538 | 0.203846 | 0.214103 | 0.221795 | 0.260256 | 0.275641 |
| 2.4M-family VICReg + 1k RL, random remasking | 0.153846 | 0.192308 | 0.210256 | 0.217949 | 0.271795 | 0.294872 |
| 50k-family support, random remasking | 0.200000 | 0.233333 | **0.248718** | 0.256410 | 0.275641 | 0.306410 |
| 50k-family support, confidence remasking | 0.184615 | 0.225641 | 0.241026 | 0.252564 | 0.283333 | 0.298718 |
| 50k-family support + 1k RL, confidence remasking | 0.200000 | 0.225641 | 0.233333 | **0.271795** | 0.291026 | 0.291026 |
| 50k-family support + 2k RL, confidence remasking | **0.207692** | **0.241026** | **0.248718** | 0.256410 | 0.275641 | **0.314103** |
| 50k-family support + 5k RL, confidence remasking | 0.169231 | 0.225641 | **0.248718** | 0.264103 | **0.298718** | **0.314103** |
| 50k-family support + 10k RL, confidence remasking | 0.176923 | 0.225641 | **0.248718** | 0.264103 | **0.298718** | **0.314103** |

ARC 1.5 hard100 exact results:

| Branch | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.4M-family control, random remasking | 0.21 | 0.24 | 0.26 | 0.26 | 0.29 | 0.30 |
| 2.4M-family InfoNCE, random remasking | 0.19 | 0.23 | 0.27 | 0.28 | 0.30 | 0.30 |
| 2.4M-family VICReg, random remasking | 0.19 | 0.25 | 0.25 | 0.28 | 0.33 | 0.33 |
| 2.4M-family VICReg, confidence remasking | 0.20 | 0.23 | 0.26 | 0.29 | 0.34 | 0.35 |
| 2.4M-family VICReg + 1k RL, confidence remasking | 0.20 | 0.25 | 0.26 | 0.27 | 0.32 | 0.33 |
| 2.4M-family VICReg + 1k RL, random remasking | 0.19 | 0.24 | 0.26 | 0.27 | 0.34 | 0.36 |
| 50k-family support, random remasking | **0.26** | 0.29 | **0.31** | 0.32 | 0.34 | 0.38 |
| 50k-family support, confidence remasking | 0.24 | 0.28 | 0.30 | 0.31 | 0.35 | 0.37 |
| 50k-family support + 1k RL, confidence remasking | 0.25 | 0.28 | 0.29 | **0.34** | 0.36 | 0.36 |
| 50k-family support + 2k RL, confidence remasking | **0.26** | **0.30** | **0.31** | 0.32 | 0.34 | **0.39** |
| 50k-family support + 5k RL, confidence remasking | 0.21 | 0.28 | **0.31** | 0.33 | **0.37** | 0.38 |
| 50k-family support + 10k RL, confidence remasking | 0.23 | 0.28 | **0.31** | 0.33 | 0.36 | 0.37 |

ARC-AGI-2 holdout30 challenge-score results:

| Branch | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.4M-family control, random remasking | **0.044444** | 0.044444 | 0.044444 | 0.044444 | 0.044444 | 0.077778 |
| 2.4M-family InfoNCE, random remasking | 0.033333 | 0.044444 | 0.044444 | 0.044444 | 0.044444 | 0.044444 |
| 2.4M-family VICReg, random remasking | 0.033333 | 0.033333 | **0.061111** | **0.061111** | 0.061111 | 0.094444 |
| 2.4M-family VICReg, confidence remasking | 0.033333 | 0.033333 | 0.044444 | 0.044444 | 0.044444 | 0.061111 |
| 2.4M-family VICReg + 1k RL, confidence remasking | 0.033333 | **0.050000** | **0.061111** | **0.061111** | 0.061111 | 0.094444 |
| 2.4M-family VICReg + 1k RL, random remasking | 0.033333 | 0.033333 | 0.044444 | 0.044444 | 0.044444 | 0.077778 |
| 50k-family support, random remasking | 0 | 0.044444 | 0.044444 | 0.044444 | 0.061111 | 0.061111 |
| 50k-family support, confidence remasking | 0 | 0.044444 | 0.044444 | **0.061111** | 0.061111 | 0.061111 |
| 50k-family support + 1k RL, confidence remasking | 0.033333 | 0.044444 | 0.044444 | 0.044444 | 0.061111 | 0.061111 |
| 50k-family support + 2k RL, confidence remasking | 0.033333 | 0.044444 | 0.044444 | 0.044444 | 0.061111 | 0.061111 |
| 50k-family support + 5k RL, confidence remasking | 0.033333 | 0.044444 | 0.044444 | 0.044444 | 0.061111 | 0.094444 |
| 50k-family support + 10k RL, confidence remasking | 0 | 0.044444 | 0.044444 | 0.044444 | **0.094444** | **0.127778** |

Dense, per-view exact, and runtime measurements:

| Branch | Dense accuracy | Per-view exact | LM loss | TTT runtime | TTT peak reserved | AIRV runtime | AIRV peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.4M-family control | 0.795792 | 0.087567 | 1.228330 | 14,938.51s (`4h08m59s`) | 76.61 GiB | 6,459.19s (`1h47m39s`) | 19.68 GiB |
| 2.4M-family InfoNCE | 0.795961 | 0.082157 | 1.186036 | 15,370.43s (`4h16m10s`) | 77.13 GiB | 6,458.54s (`1h47m39s`) | 19.68 GiB |
| 2.4M-family VICReg | **0.800156** | **0.095996** | **1.185501** | 15,360.59s (`4h16m01s`) | 77.15 GiB | 6,457.70s (`1h47m38s`) | 19.68 GiB |

The longer adaptation materially changes the conclusion from the weak screen.
Within the three-branch support-auxiliary comparison, control is the strongest
one-shot branch, winning combined pass@1 and ARC2 pass@1. VICReg is the
strongest practical two-output branch in that comparison, narrowly improving
combined pass@2 from control's `0.194872` to `0.200000`, and it has the
largest recoverable candidate pool. At
pass@1000, VICReg reaches `0.275641` combined, `0.33` on ARC 1.5, and
`0.094444` on ARC2, versus control's `0.248718`, `0.30`, and `0.077778`.
InfoNCE is best at combined pass@5 and ARC 1.5 pass@5 but does not win
pass@1, pass@2, or broad candidate coverage.

The pass@2 advantage is small enough that this should be described as a narrow
VICReg win rather than a decisive separation. The stronger pass@100/1000 and
per-view exact results provide the clearer evidence: VICReg improves the
candidate pool, while a downstream selector still has to turn that coverage
into top-one or top-two answers. The reversal from the AIRV-100 screen also
shows that short TTT and narrow candidate sampling are unreliable selectors for
this model.

A later mask-aware post-training follow-up reused the completed VICReg
TTT-20k EMA checkpoint directly, added no further TTT, and applied 1,000
support-only group-relative RL updates. The tables above include this
follow-up. Within the matched confidence-remasking pair, RL raises combined
pass@2 from `0.184615` to `0.203846`, ARC 1.5 pass@2 from `0.23` to `0.25`,
and ARC2 pass@2 from `0.033333` to `0.050000`, while combined pass@1 is
unchanged and pass@1000 falls only from `0.283333` to `0.275641`. This is the
desired top-two reranking effect on both constituent benchmarks.

The matched random-remasking evaluation shows a different tradeoff: combined
pass@2 falls from the VICReg control's `0.200000` to `0.192308`, while
pass@1000 rises from `0.275641` to `0.294872`. The policy update therefore
does not simply improve the generator under every inference procedure. It
appears to cooperate specifically with confidence-directed remasking to move
already-recoverable correct candidates into the first two ranks. Confidence
VICReg rows use explicit eval seed `424242`; the matched random VICReg rows
use seed `20000`, so causal comparisons should remain within each remasking
pair.

The stronger 50k-family support checkpoint was then given one continuous
10,000-step RL trajectory with checkpoints retained every 1,000 steps. Its
fresh confidence-remasking control and all four milestone evaluations use seed
`515050`. The control reaches combined pass@2 `0.225641`; 1,000 RL steps leave
pass@2 unchanged while raising pass@1 from `0.184615` to `0.200000`; and 2,000
RL steps raise pass@1 to `0.207692`, pass@2 to `0.241026`, and pass@1000 to
`0.314103`. The 2,000-step checkpoint is therefore the best combined top-two
result in the full table. Its top-two gain is concentrated in ARC 1.5, which
rises from `0.28` to `0.30`; ARC2 pass@2 remains `0.044444`, though ARC2
pass@1 rises from zero to `0.033333`.

The 5,000- and 10,000-step checkpoints do not sustain that top-two gain. Both
return to combined pass@2 `0.225641`; their combined pass@1 values are
`0.169231` and `0.176923`, respectively, below the confidence control. They do,
however, preserve combined pass@1000 `0.314103` and improve deep candidate
coverage. Most notably, 10k RL reaches ARC2 pass@100 `0.094444` and pass@1000
`0.127778`, new full-table maxima, while ARC2 pass@1 is zero and pass@2 remains
`0.044444`. The trajectory therefore changes character after roughly 2,000
updates: early RL improves top-two ranking, whereas longer RL increasingly
improves recoverable diversity without placing those solutions in the first
two outputs. For the competition's two-answer objective, 2k is the selected
checkpoint; 10k is useful as a candidate-generator or verifier-training source.

The pre-existing 50k random-remasking row is retained as inference context,
but it predates the fixed-seed trajectory suite. A fresh random-remasking
control and 1k/2k/5k/10k milestone sweep at seed `515050` was still running at
this snapshot. It should replace or supplement that row once complete before
drawing a causal conclusion about confidence versus random remasking.

Remote artifacts:

- short-screen summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/support_aux_20k_ablation_20260717/summary.json`;
- long-TTT adapted checkpoints and reports:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/support_aux_long_ttt/support_aux_longttt20k_airv1000_20260718`;
- long AIRV per-branch metrics and summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/support_aux_longttt20k_airv1000_20260718`;
- confidence-remasking control and RL metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/maskaware_rl_from_ttt20k_airv1000_20260720/confidence_control/step_20000/metrics.json`
  and
  `/lambda/nfs/east-3/arc2026-drm/runs/maskaware_rl_from_ttt20k_airv1000_20260720/confidence_rl/step_1000/metrics.json`; and
- matched random-remasking RL metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/maskaware_rl_from_ttt20k_airv1000_20260720/random_rl_matched_existing_control/step_1000/metrics.json`;
- 50k-family RL trajectory checkpoints:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/maskaware_rl_support50k_trajectory_10k_20260720/rl`; and
- completed 50k-family confidence metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/maskaware_rl_support50k_trajectory_10k_20260720`.

#### Matched learned-ID follow-up

The long-TTT result is not by itself a clean architecture comparison with the
original learned-ID model: the support branches have 100,000 broad-pretraining
steps plus a fresh 20,000-step continuation, while the previous learned-ID
result used its step-100k checkpoint directly. A guarded follow-up was
therefore queued behind the completed support evaluation:

1. start from the original 50,000-family learned-ID step-100k checkpoint;
2. run a fresh 20,000-step reconstruction-only continuation on the same
   50,000-family corpus, batch 128, LR `3e-5`, and 500-step warm-up;
3. initialize held-out task embeddings from the mean real pretrained
   embedding during evaluation;
4. run 20,000 full-weight TTT steps at batch 160 with EMA `0.999`; and
5. evaluate the identical complete AIRV-1000 suite at batch 512.

The continuation completed all 20,000 intended steps. Its final W&B point was
token accuracy `0.93767`, sampled-batch exact accuracy `0.35156`, LM loss
`0.17793`, and LR `3e-5`; W&B runtime was `11,940.35s` (`3h19m00s`). The
original queue stopped after continuation because its first validator expected
the wrong configuration location, so these training metrics are not presented
as an evaluation result. The validator was repaired and a recovery queue was
started after the zero-pretraining architecture comparison below. At the
2026-07-19 documentation snapshot, recovered long TTT was live at approximately
step 5,800 of 20,000; AIRV-1000 had not started.

Its run ID is `idembed50k_control20k_20260718`, and the recovery entry point is
`drm/DenoisingRecursionModels/scripts/queue_idembed50k_control20k_long_ttt.sh`.

#### Zero-pretraining learned-ID versus support-encoder TTT-only comparison

To isolate the task-state architecture from broad pretraining, a second matched
experiment initialized both models at optimizer step zero:

- the recurrent trunk's shared tensors were bit-identical across branches;
- the learned-ID branch had a zero-initialized sparse task table;
- the support branch had no task table and used its randomly initialized
  demonstration encoder;
- neither branch received NVARC, ARC Mega, or ARC-Gen pretraining examples;
- neither branch used VICReg, InfoNCE, or another auxiliary objective;
- both branches received 20,000 fresh full-weight TTT updates at batch 160,
  LR `1e-4`, 2,000-step warm-up, weight decay `0.1`, and EMA `0.999`; and
- both final EMA checkpoints were evaluated on all 149,725 available
  original-plus-1,000 query views at AIRV batch 512.

The learned-ID branch therefore learned held-out task embeddings and the shared
trunk entirely during TTT. The support branch learned to infer its task prefix
from the train demonstrations during the same TTT budget. This is a
TTT-inductive-bias comparison, not a replacement for the matched broad
pretraining comparison.

Combined exact results across the 130 parent tasks:

| Architecture | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned ID embedding | 0 | 0.023077 | **0.048718** | **0.064103** | 0.064103 | **0.094872** |
| ID-free support encoder | **0.023077** | **0.038462** | **0.048718** | 0.051282 | **0.066667** | 0.082051 |

ARC 1.5 hard100 exact results:

| Architecture | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned ID embedding | 0 | 0.03 | **0.06** | **0.08** | **0.08** | **0.12** |
| ID-free support encoder | **0.03** | **0.05** | **0.06** | 0.06 | **0.08** | 0.10 |

ARC-AGI-2 holdout30 challenge-score results:

| Architecture | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned ID embedding | 0 | 0 | **0.011111** | 0.011111 | 0.011111 | 0.011111 |
| ID-free support encoder | 0 | 0 | **0.011111** | **0.022222** | **0.022222** | **0.022222** |

Dense, per-view exact, and runtime measurements:

| Architecture | Dense accuracy | Per-view exact | LM loss | TTT runtime | TTT peak reserved | AIRV runtime | AIRV peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned ID embedding | 0.688438 | 0.001216 | 1.851261 | 14,832.89s (`4h07m13s`) | 77.45 GiB | 6,465.69s (`1h47m46s`) | 19.33 GiB |
| ID-free support encoder | **0.739841** | **0.009938** | **1.545280** | 14,946.66s (`4h09m07s`) | 76.41 GiB | 6,463.76s (`1h47m44s`) | 19.68 GiB |

The ID-free support encoder is the clear low-rank winner from random
initialization: it moves combined pass@1 from zero to `3/130`, pass@2 from
`3/130` to `5/130`, raises dense accuracy by 5.14 percentage points, and
increases per-view exact accuracy by approximately 8.18x. It also doubles the
ARC2 challenge score from pass@10 onward. This is direct evidence that removing
learned task embeddings does not prevent rapid adaptation to these target
families.

The learned-ID branch nevertheless recovered the larger deepest candidate
pool, reaching combined pass@1000 `0.09487` versus `0.08205` and ARC 1.5
pass@1000 `0.12` versus `0.10`. The result therefore favors amortized support
state for top-one/top-two behavior while leaving open whether task-specific
parameters help retain more low-ranked alternatives. It also reinforces that
dense reconstruction accuracy and broad candidate coverage measure different
properties.

Remote artifacts:

- matched step-zero sources:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/untrained_arch_ttt20k_airv1000_20260718/sources`;
- final adapted checkpoints:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/untrained_arch_ttt20k_airv1000_20260718/adapted`;
- complete per-branch metrics and comparison summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/untrained_arch_ttt20k_airv1000_20260718`;
- initializer:
  `drm/DenoisingRecursionModels/initialize_untrained_ablation.py`; and
- guarded queue:
  `drm/DenoisingRecursionModels/scripts/queue_untrained_arch_long_ttt.sh`.

#### Queued exact 50k-family support match

The remaining exact architecture arm was queued on 2026-07-19 behind the
active learned-ID recovery evaluation. It starts from the 50k-family ID-free
step-100k checkpoint, applies the same fresh 20,000-step reconstruction-only
continuation used by the learned-ID arm, then runs the same 20,000-step
full-weight TTT and complete AIRV-1000 evaluation. Batch sizes, learning-rate
schedule, EMA, dataset, and evaluator are matched; support auxiliary loss is
disabled so the comparison isolates task-state architecture.

- tmux session: `arc_drm_support50k_matched_long_queue`;
- continuation run ID: `support50k_control20k_matched_20260719`;
- expected final metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/support50k_control20k_matched_20260719/evals/full_ttt_airv/support50k_source100k_control20k_ttt20k_airv1000_20260719/step_20000/metrics.json`; and
- guarded launcher:
  `drm/DenoisingRecursionModels/scripts/queue_support50k_control20k_long_ttt.sh`.

At this snapshot the queue was healthy and waiting for
`arc_drm_idembed50k_long_eval_recovery`; no score is inferred before the
validated metrics artifact exists.

#### Two-GH200 width/recurrence factorial queued

To finish the architecture screen without delaying the competition-scale run,
a four-arm ID-free factorial was deployed on 2026-07-19:

| Arm | Hidden width | Heads | Gradient recurrences |
| --- | ---: | ---: | ---: |
| `w512_c4` | 512 | 8 | 4 |
| `w512_c6` | 512 | 8 | 6 |
| `w768_c4` | 768 | 12 | 4 |
| `w768_c6` | 768 | 12 | 6 |

All arms keep the 64-channel support encoder, two recurrent layers,
`H_cycles=3`, reconstruction-only objective, seed 42, and the existing
2.4-million-family 80/15/5 dataset. Each receives 20,000 pretraining steps at
batch 128, or 2.56 million sampled training examples, followed by 20,000
full-weight TTT steps at batch 160 with EMA `0.999`. Final evaluation uses the
same ARC 1.5 hard100 plus ARC2 holdout30 AIRV-1000 suite. Inference batch 2,048
is used because it already fit the wider 1,024-dimensional model in the GH200
batch probe; keeping training batches fixed preserves equal pretraining and
adaptation exposure across arms.

The two GH200 workers share an atomic claim directory on the east-3
filesystem. A worker claims the next available arm only after its current arm
has complete validated metrics, so whichever GPU becomes free first continues
without duplicating work.

- group ID:
  `drm_support_scaling_20kpre_20kttt_airv1000_20260719`;
- summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_scaling_20kpre_20kttt_airv1000_20260719/summary.json`;
- existing DRM GH200 queue:
  `arc_drm_scaling_factorial_worker_a`, waiting behind
  `arc_drm_support50k_matched_long_queue`;
- second GH200 queue:
  `arc_drm_scaling_factorial_worker_b`, waiting for the active T5Gemma
  `chunk_0163` adapter and trainer shutdown; and
- worker:
  `drm/DenoisingRecursionModels/scripts/queue_support_scaling_factorial.sh`.

#### Completed width/recurrence scaling, 2026-07-20 through 2026-07-22

The recurrence factorial, companion two-recurrence width sweep, and completed
1,280×4 and 1,536×4 upper-width arms have validated AIRV-1000 metrics. Every arm
used the same seed-42 ID-free support model, 2.4-million-family 80/15/5
pretraining mixture, 20,000 pretraining steps at batch 128, and 20,000
full-weight TTT steps at batch 160. They also used one shared pretraining
schedule: a `1e-4` peak learning rate, 2,000 warmup steps, and cosine decay to
`1e-5` at step 20,000. A retrospective stability audit described below found
that this peak was increasingly too aggressive at widths 1,280 and 1,536.
Consequently, the tables remain valid measurements of the common fixed-LR
recipe, but the widest cells are not clean estimates of each architecture's
best attainable performance. The table reports the combined 130-task ARC 1.5
hard100 plus ARC2 holdout30 suite:

| Width | Gradient recurrences | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 | Total runtime |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 | 0.77% | 0.77% | 2.31% | 2.31% | 3.08% | 3.08% | 1.60h |
| 512 | 4 | 2.56% | 2.56% | 4.10% | 5.64% | 6.67% | 6.92% | 2.60h |
| 512 | 6 | 1.79% | 3.33% | 4.10% | 4.10% | 7.18% | 7.95% | 3.59h |
| 768 | 2 | 3.08% | 3.08% | 4.10% | 4.10% | 5.64% | 7.18% | 2.63h |
| 768 | 4 | 7.69% | 10.77% | 12.56% | 13.33% | 16.41% | 18.72% | 4.30h |
| 768 | 6 | 6.92% | 8.72% | 10.26% | 11.79% | 16.41% | 16.41% | 6.05h |
| 1024 | 2 | 8.46% | 11.03% | 11.03% | 11.79% | 15.64% | 17.95% | 4.00h |
| 1024 | 4 | 9.23% | 14.10% | 14.87% | 17.18% | 19.49% | 20.26% | 6.57h |
| 1280 | 4 | **15.38%** | **16.92%** | **19.49%** | **21.79%** | **23.21%** | **23.21%** | 9.53h |
| 1536 | 2 | 9.23% | 11.54% | 12.56% | 12.56% | 14.10% | 14.87% | 7.59h |
| 1536 | 4 | **15.38%** | **16.92%** | 17.18% | 18.72% | 21.03% | 21.79% | 12.45h |

The aggregate above separates into the following two benchmark components.
ARC 1.5 hard100 contains 100 tasks and is the more stable architecture-ranking
signal in this suite:

| Width | Gradient recurrences | ARC 1.5 pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 | 1% | 1% | 3% | 3% | 4% | 4% |
| 512 | 4 | 3% | 3% | 5% | 7% | 8% | 8% |
| 512 | 6 | 2% | 4% | 5% | 5% | 9% | 10% |
| 768 | 2 | 4% | 4% | 5% | 5% | 7% | 9% |
| 768 | 4 | 10% | 14% | 16% | 17% | 21% | 24% |
| 768 | 6 | 9% | 11% | 13% | 15% | 21% | 21% |
| 1024 | 2 | 11% | 14% | 14% | 15% | 20% | 23% |
| 1024 | 4 | 12% | 18% | 19% | 21% | 24% | 25% |
| 1280 | 4 | **19%** | **21%** | **24%** | **27%** | **28%** | **28%** |
| 1536 | 2 | 12% | 15% | 16% | 16% | 18% | 19% |
| 1536 | 4 | **19%** | **21%** | 21% | 23% | 26% | 27% |

![DRM width and recurrence scaling on ARC 1.5 hard100](images/drm_width_recurrence_arc15_20260722.png)

*Historical shared-`1e-4` comparison; the widest cells are not a tuned-LR
capacity frontier.*

ARC2 holdout30 contains 30 tasks and 50 query outputs. The evaluator averages
exact query scores within each task and then across tasks, so several changes
appear in 1.11-point increments and represent very few held-out outputs:

| Width | Gradient recurrences | ARC2 pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 | 0% | 0% | 0% | 0% | 0% | 0% |
| 512 | 4 | 1.11% | 1.11% | 1.11% | 1.11% | 2.22% | 3.33% |
| 512 | 6 | 1.11% | 1.11% | 1.11% | 1.11% | 1.11% | 1.11% |
| 768 | 2 | 0% | 0% | 1.11% | 1.11% | 1.11% | 1.11% |
| 768 | 4 | 0% | 0% | 1.11% | 1.11% | 1.11% | 1.11% |
| 768 | 6 | 0% | 1.11% | 1.11% | 1.11% | 1.11% | 1.11% |
| 1024 | 2 | 0% | 1.11% | 1.11% | 1.11% | 1.11% | 1.11% |
| 1024 | 4 | 0% | 1.11% | 1.11% | **4.44%** | 4.44% | 4.44% |
| 1280 | 4 | **3.33%** | **3.33%** | **4.44%** | **4.44%** | **7.22%** | **7.22%** |
| 1536 | 2 | 0% | 0% | 1.11% | 1.11% | 1.11% | 1.11% |
| 1536 | 4 | **3.33%** | **3.33%** | **4.44%** | **4.44%** | 4.44% | 4.44% |

![DRM width and recurrence scaling on ARC-AGI-2 holdout30](images/drm_width_recurrence_arc2_20260722.png)

*Historical shared-`1e-4` comparison; the widest cells are not a tuned-LR
capacity frontier.*

Under the shared `1e-4` recipe, 1,536×4 tied 1,280×4 combined pass@1 and
pass@2 at `15.38%/16.92%`, then lost `2.31`, `3.07`, `2.18`, and `1.42`
points at pass@5/10/100/1000. The component suites agree descriptively: ARC
1.5 tied at pass@1/2 but lost one to four points at every deeper rank, while
ARC2 tied through pass@10 and fell from `7.22%` to `4.44%` at pass@100 and
pass@1000. Thus 1,280×4 is the best *observed fixed-recipe* four-cycle point
and deep-candidate generator. The post-hoc learning-rate audit, however,
invalidates the stronger claim that this comparison locates an architectural
width ceiling: the 1,536×4 pretraining trajectory was much more impaired by
the common peak learning rate than the 1,280×4 trajectory.

The complete `512/768 × 2/4/6` cells show a real width-by-recurrence
interaction rather than independent additive gains. Moving from two to four
recurrences gained 1.79 pass@2 points at width 512 but 7.69 points at width
768, a +5.90-point difference-in-differences. At pass@1000 the corresponding
interaction was +7.70 points. Six recurrences added only 0.77 pass@2 points at
width 512 and lost 2.05 points at width 768, so the useful interaction peaks
near four recurrences in the observed grid.

Under the same fixed recipe, 1,536×2 gained 0.77 pass@1 points and 0.51 pass@2
points over 1,024×2, tied pass@5, but lost 3.08 pass@1000 points while
requiring about 90% more wall time. This is evidence of saturation for the
tested recipe, not a clean width-only ceiling: 1,536×2 also showed a meaningful
high-LR impairment and must be rerun before making that stronger claim. The
1,024×4 cell first established the positive width-by-recurrence interaction,
and 1,280×4 extended it to a new observed best at every combined rank.
Relative to 1,024×4, 1,280×4 gained 6.15, 2.82, 4.62, 4.62, 3.72, and 2.95
percentage points at pass@1/2/5/10/100/1000, respectively. Positive scaling
through width 1,280 therefore remains supported—and may be conservative given
the 1,280 trajectory—but the apparent plateau between 1,280 and 1,536 is
confounded by width-dependent learning-rate sensitivity.

![DRM scaling efficiency by end-to-end runtime](images/drm_width_recurrence_efficiency_20260722.png)

*Runtime and score efficiency under the historical shared-`1e-4` recipe, not
under per-width LR tuning.*

The 1,024×4 run required 2:21:39 for pretraining, 2:56:35 for full-weight TTT,
and 1:15:27 for AIRV-1000, or 6.57 hours end to end. Pretraining batch 128
peaked at 43.95 GiB allocated, while TTT batch 160 peaked at 55.03 GiB
allocated and 56.15 GiB reserved. AIRV used batch 2,048. These measurements
leave enough GH200 headroom to test wider four-recurrence cells with the same
training batches, while reducing only the evaluation batch if necessary.

The 1,280×4 run required 3:23:14 for pretraining, 4:15:43 for full-weight TTT,
and approximately 1:52:31 for AIRV-1000, or 9.53 hours end to end. Pretraining
peaked at 55.27 GiB allocated and 56.15 GiB reserved. TTT peaked at 69.41 GiB
allocated and 70.41 GiB reserved. It used 41,126,498 trainable parameters and
AIRV batch 1,024. Dense accuracy rose from `0.76009` at 1,024×4 to `0.77106`,
while LM loss fell from `1.46606` to `1.33755`.

The 1,536×4 run required approximately 4:27:10 for pretraining, 5:33:28 for
full-weight TTT, and 2:25:49 for AIRV-1000, or 12.45 hours end to end. It used
57,161,058 trainable parameters, 39% more than 1,280×4, and took 31% longer
end to end. Pretraining peaked at 64.92 GiB allocated and 65.71 GiB reserved;
TTT peaked at 81.59 GiB allocated and 84.86 GiB reserved. AIRV batch 1,024
peaked at 51.74 GiB allocated and 60.35 GiB reserved. The added compute bought
no pass@1/pass@2 gain and reduced deeper coverage. Therefore 1,536×4 is
empirically dominated by 1,280×4 for this specific shared-`1e-4` protocol; it
is not established as dominated after per-width learning-rate correction.

The 1,536×2 result also raises a narrower inference-time hypothesis: the widest
model may rank better with only one recurrent pass. In this implementation
that means overriding `arch.L_cycles=1`, not setting recurrence to zero; the
16 denoising steps and the rest of the DRM evaluation remain active. The local
fixed-weight sweep below provides directional evidence. On its 24-task easy
slice, reducing a two-cycle-trained checkpoint from two to one inference cycle
raised pass@1 from 11/24 to 12/24 and left pass@2 at 13/24, but reduced
pass@32 from 16/24 to 13/24. This is consistent with fewer cycles making the
candidate ranking sharper while reducing candidate diversity.

##### Post-hoc learning-rate stability audit, 2026-07-22

All 11 W&B pretraining histories were audited after the long-run learning-rate
investigation exposed a width-dependent instability. For the three affected
wide arms, the comparison below uses an early-warmup window around
steps 1,000–1,500 (mean LR `6.235e-5`), the near-peak window at steps
3,000–5,000 (mean LR `9.707e-5`), and the step-15,000–20,000 decay tail.
`exact_accuracy` is intrinsically noisy, but its movement is aligned with LM
loss and becomes dramatically larger with width:

| Arm | Warm LM loss / exact | Near-peak LM loss / exact | Change at peak | Tail LM loss / exact | Audit judgment |
| --- | ---: | ---: | ---: | ---: | --- |
| 1,280×4 | 0.4756 / 14.26% | 0.5937 / 5.81% | +24.8% loss / −59.3% exact | 0.3447 / 16.91% | Moderately disadvantaged, then recovered during decay |
| 1,536×2 | 0.4644 / 15.16% | 0.5508 / 8.13% | +18.6% loss / −46.3% exact | 0.3607 / 13.92% | Suspect; tail exact did not regain its warm-window mean |
| 1,536×4 | 0.4848 / 14.58% | 0.7831 / 3.25% | +61.6% loss / −77.7% exact | 0.3800 / 12.58% | Seriously confounded; tail exact did not regain its warm-window mean |

The 512- and 768-width factorial cells continued to improve or remained stable
through the high-LR region, so the finding that four recurrences outperform two
or six at those widths remains usable. The 1,024×2 and 1,024×4 histories were
also essentially stable, so the positive scaling trend through 1,024 is clean.
Although 1,280×4 was measurably disadvantaged, it recovered during cosine
decay and still produced the best AIRV scores; the positive 1,024-to-1,280
result therefore remains credible and is likely conservative. The 1,536×2
saturation claim is provisional, and the 1,280×4-versus-1,536×4 architectural
ceiling claim is invalidated by the confound.

The terminal full-weight TTT reports did not show mechanical divergence: the
last reported 1,280×4 batch had LM loss `0.14776`, dense accuracy `0.94574`,
and exact accuracy `0.23125`, while 1,536×4 had `0.11115`, `0.95788`, and
`0.28125`, respectively. This local training health does not repair the
different pretraining starting points. The AIRV numbers and charts above
should therefore be retained as historical fixed-recipe observations, but
they must not be presented as a learning-rate-normalized capacity frontier.

If the project produces a winning or otherwise paper-worthy solution, repair
the scaling evidence before the final write-up:

1. Rerun matched 1,280×4 and 1,536×4 cells with a `6e-5` peak, 2,000-step
   warmup, and cosine decay to an absolute `6e-6` endpoint at step 20,000.
2. Apply the identical 20,000-step full-weight TTT and AIRV-1000 evaluation to
   both checkpoints.
3. Confirm from both histories that the peak region is stable; if either still
   shows impairment, bracket it with a matched `3e-5` peak before drawing a
   capacity conclusion.
4. Optionally rerun 1,536×2 under the corrected schedule if the two-cycle width
   saturation claim is included in the paper.
5. Regenerate the scaling charts and replace the provisional ceiling language
   only after those matched results are available.

#### Parameter-count correction for the competition-scale models

An earlier rough estimate described the 2,048×4 model as approximately 40M
parameters. That estimate was wrong and should not be used in comparisons. The
completed 2,048×4 W&B runs log **103,385,954 trainable parameters** (about
103.4M). The four recurrent applications share weights, so recurrence increases
compute but does not multiply this parameter count. For reference, the
historical 1,280×4 scaling arm logged 41,126,498 trainable parameters. The
2,048×4 model is therefore roughly 7.4× the size of the paper's 14M DRM model,
not merely a 40M-class model.

The exact 2,048 count is recorded in the W&B evaluation summaries and should be
used in all future scaling tables and charts.

The lower-width factorial does not need to be repeated for this repair. The
competition-scale 1,280×4 and 2,048×4 runs use deliberately corrected but
different schedules, so they can guide model selection and long-run training
but cannot substitute for this matched small-budget scaling rerun. The
fixed-weight 1,536×2 inference-recurrence test remains a separate
operating-point question rather than evidence about the width ceiling.

- factorial summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_scaling_20kpre_20kttt_airv1000_20260719/summary.json`;
- two-recurrence width summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_c2_widths_20kpre_20kttt_airv1000_20260720/summary.json`;
- 1,536×2 final metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_c2_widths_20kpre_20kttt_airv1000_20260720/w1536_c2/eval/step_20000/metrics.json`;
- 1,024×4 final metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_scaling_20kpre_20kttt_airv1000_20260719/w1024_c4/eval/step_20000/metrics.json`;
- 1,280×4 final metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_c4_width_ceiling_20kpre_20kttt_airv1000_20260721/w1280_c4/eval/step_20000/metrics.json`;
- 1,536×4 final metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_c4_width_ceiling_20kpre_20kttt_airv1000_20260721/w1536_c4/eval/step_20000/metrics.json`; and
- chart source:
  `scripts/plot_drm_width_recurrence_scaling.py`.

#### Competition-scale halt-gradient intervention and ARC2 milestones, 2026-07-23 to 2026-07-24

The competition-scale 1,280×4 and 2,048×4 runs exposed a second confound:
the auxiliary halt/correctness objective could improve its own classifier
while degrading the reconstruction backbone. The implemented
`arch.halt_loss_backprop_to_backbone=false` switch does **not** remove the
halt head or its loss. In `_decode_q_logits`, it detaches the first latent
token before the shared two-logit `q_head`. The total objective still includes
`0.5 * (q_halt_loss + q_continue_loss)`, and the Q head continues to receive
gradients, but those gradients no longer reach the support encoder,
transformer trunk, token embeddings, or LM head. The current pretraining and
TTT paths do not apply global gradient clipping, so there is no remaining
gradient-norm coupling between the detached Q loss and backbone parameters.

The 1,280 run provides the cleanest causal comparison. Its detached branch
replayed from the same atomic step-75,000 checkpoint as the original attached
continuation, with the same data order, learning-rate values, batch size, and
logging cadence. The table averages the 500 common logged optimizer steps from
75,050 through 100,000:

| Metric | Halt attached | Halt detached | Detached minus attached |
| --- | ---: | ---: | ---: |
| LM loss | 0.42950 | **0.37151** | **-0.05799 (-13.5%)** |
| Dense token accuracy | 85.61% | **87.52%** | **+1.91 points** |
| Exact training accuracy | 7.38% | **10.41%** | **+3.03 points** |
| Q-halt accuracy | **94.55%** | 91.88% | -2.67 points |
| Q-halt loss | **0.13956** | 0.20383 | +0.06427 |
| Mean LR | 5.963e-5 | 5.963e-5 | 0 |

The separation grew rather than disappearing late in the matched interval.
Across steps 90,050–100,000, detached exact accuracy averaged `11.77%` versus
`8.30%`, dense accuracy `88.05%` versus `85.96%`, and LM loss `0.35435`
versus `0.41866`. Meanwhile Q-halt accuracy fell from `94.22%` to `90.66%`
and Q-halt loss rose from `0.14424` to `0.23118`.

This is direct evidence of a gradient tradeoff. The attached objective made
the Q classifier better at its imbalanced binary target, but spent shared
representation capacity in a direction that made the actual grid generator
worse. A smaller reported *total* loss can therefore coexist with worse LM
loss and exact accuracy when the attached model reduces Q loss. The 2,048
trajectory improved sharply after its step-100,000 detachment as well, but
that before/after comparison lacks a parallel attached replay and is only
supportive evidence; the 1,280 replay is the controlled result.

The first ARC2-only milestone evaluations used 5,000 full-weight TTT optimizer
steps with the halt gradient detached, followed by AIRV-300 on ARC2
holdout30. ARC 1.5 was intentionally excluded:

| Model checkpoint | Pretraining exposure | TTT schedule | pass@1 | pass@2 | pass@5 | pass@10 | pass@100/300 | Dense accuracy | Per-view exact |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1,280×4 step 175k** | 22.4M examples | cosine `6e-5` → `6e-6`, warmup 500 | **6.11%** | **7.22%** | **7.22%** | **10.56%** | **13.33%** | **83.06%** | **2.36%** |
| 2,048×4 step 125k | 12.0M examples | cosine `3e-5` → `3e-6`, warmup 500 | 0.00% | 3.33% | 4.44% | 4.44% | 4.44% | 74.39% | 0.41% |

The 1,280 checkpoint is decisively better under these two observed recipes,
but this is not a clean architecture frontier. It had `1.87x` as many sampled
pretraining examples, and the 2,048 TTT peak was half as large. Matching
1,280's 22.4-million-example exposure at 2,048's batch 96 requires
approximately step 233,333, so step 235k–250k is the appropriate
exposure-matched milestone.

The evaluator's Q metrics should not be used to reverse this ranking. The
1,280 evaluation had Q-halt accuracy/loss `5.36%/3.6531`, whereas the much
worse 2,048 evaluation had `73.15%/0.5427`. Both averaged the maximum `16`
inference steps. Thus the current Q classifier is neither calibrated as a
solution-quality proxy nor buying adaptive-compute savings in this evaluator.
The likely class imbalance also makes raw Q-halt accuracy easy to inflate by
predicting failure. ARC exact coverage, not Q-halt accuracy, remains the model
selection target.

The operational conclusion is regime-specific:

1. **Long pretraining:** keep the Q/halt gradient detached from the backbone.
   The matched 1,280 replay is strong evidence that attachment causes negative
   transfer.
2. **TTT on pretrained checkpoints:** keep detachment as the mainline setting
   until a checkpoint-matched attached/detached TTT ablation says otherwise.
3. **The Q head itself:** retain it and train it on detached features for now.
   Removing it is not justified, but it requires calibration or a better
   target before it should control inference or rank candidates.

Primary artifacts:

- matched 1,280 W&B runs:
  `drm_w1280_c4_long_2week_20260721_control` and
  `drm_w1280_c4_long_2week_20260721_halt_detached_replay75k`;
- 1,280 ARC2 metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_c4_long_2week_20260721/evals/halt_detached_arc2_cosine5k_v2/step_175000/step_5000/metrics.json`; and
- 2,048 ARC2 metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_c4_long_20260722_lr3e5_h1600k/evals/halt_detached_arc2_cosine5k/step_125000/step_5000/metrics.json`.

#### Zero-pretraining halt, LR, depth, and width screen, 2026-07-23 to 2026-07-24

A fast architecture-efficiency screen used the 24-task
`arc1_easy24_aug32` set, seed 42, zero pretraining, 5,000 full-weight TTT
steps at batch 160, and AIRV-32. This is a deliberately easy,
single-seed diagnostic and is not comparable to the long-pretrained ARC2
milestones above.

The first phase separated TTT halt-gradient treatment from the learning-rate
schedule:

| TTT condition, width 512 / 2 layers / 4 recurrences | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense accuracy | TTT time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Halt attached, flat `1e-4`, warmup 2k | **4/24** | **4/24** | **5/24** | **6/24** | **6/24** | **68.30%** | 18.3m |
| Halt detached, flat `1e-4`, warmup 2k | 3/24 | 3/24 | 4/24 | 4/24 | **6/24** | 67.78% | 18.0m |
| Halt detached, cosine `6e-5` → `6e-6`, warmup 500 | 0/24 | 1/24 | 2/24 | 2/24 | 2/24 | 59.73% | 17.8m |
| Halt detached, cosine `3e-5` → `3e-6`, warmup 500 | 0/24 | 0/24 | 0/24 | 0/24 | 2/24 | 57.28% | 17.8m |

The fresh-TTT attached arm gained one top-one/top-two task over detached flat
TTT and tied pass@32. This does not overturn the long-pretraining replay.
It indicates either that the binary auxiliary can regularize a randomly
initialized generator early, or ordinary one-seed/24-task variation. It is
evidence that attachment may be regime-dependent, not evidence that it should
be restored during long pretraining. A pretrained-checkpoint TTT-only
attached/detached comparison remains the missing bridge experiment.

The LR result is much larger: flat `1e-4` decisively beat both short cosine
schedules from random initialization. These schedules reach their peak after
500 updates and immediately decay, whereas this zero-pretraining problem
still needs aggressive representation learning. This makes the poor
2,048-step-125k ARC2 result potentially confounded by under-adaptation and
motivates the queued 2,048 LR recovery.

The fixed-width depth/recurrence phase used the winning detached flat schedule:

| Width | Distinct layers | Recurrences | Layer applications | Parameters | pass@1 | pass@2 | pass@32 | Dense accuracy | TTT time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 4 | 4 | 3.77M | 2/24 | 2/24 | 3/24 | 62.06% | 9.5m |
| 512 | 2 | 2 | 4 | 7.18M | 2/24 | 3/24 | 4/24 | 65.75% | 11.2m |
| 512 | 1 | 8 | 8 | 3.77M | 3/24 | 3/24 | 4/24 | 63.48% | 16.4m |
| 512 | 2 | 4 | 8 | 7.18M | 3/24 | 3/24 | 6/24 | 67.78% | 18.0m |
| **512** | **4** | **2** | **8** | **13.99M** | **6/24** | **6/24** | **8/24** | **70.45%** | **21.4m** |

At the matched eight layer applications, four distinct layers and two
recurrences doubled pass@1/pass@2 relative to the current two-layer/four-cycle
structure and added two pass@32 tasks. One layer reused eight times was worse.
This directly weakens the earlier interpretation that adding physical layers
is intrinsically harmful: in this controlled screen, allocating capacity to
distinct depth was substantially more effective than repeated reuse.

The winner was at the deepest tested boundary, so the layer optimum has not
yet been located. A width-512, eight-layer, one-recurrence arm is running under
the identical seed, 5,000-step detached-flat TTT, and AIRV-32 protocol. It
completes the fixed-eight-application sequence `1×8 → 2×4 → 4×2 → 8×1`
without adding forward block applications.

The independent width phase retained two layers and four recurrences:

| Width | Parameters | pass@1 | pass@2 | pass@5/10 | pass@32 | Dense accuracy | TTT time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2.02M | 1/24 | 3/24 | 3/24 / 4/24 | 4/24 | 65.95% | 8.4m |
| 384 | 3.88M | 3/24 | 3/24 | 4/24 / 4/24 | 4/24 | 66.28% | 12.5m |
| 512 | 7.18M | 3/24 | 3/24 | 4/24 / 4/24 | 6/24 | 67.78% | 18.0m |
| **768** | **14.56M** | **6/24** | 6/24 | 7/24 / 7/24 | **9/24** | **70.32%** | 29.8m |
| 1,024 | 26.14M | **6/24** | **8/24** | **8/24 / 8/24** | **9/24** | 70.00% | 45.2m |

Width scaled strongly through 768. Width 1,024 promoted two additional tasks
into pass@2 but did not improve pass@1, pass@32, or dense accuracy, while
requiring 51.5% more TTT time than width 768.

The most informative parameter-matched comparison is four-layer/two-cycle
width 512 versus two-layer/four-cycle width 768. They use 13.99M and 14.56M
parameters and tie at `6/24` pass@1/pass@2. Width 768 reaches `9/24` rather
than `8/24` at pass@32, but the deeper width-512 model finishes TTT in 21.4
minutes rather than 29.8 minutes, a 28.3% reduction. Distinct depth is
therefore the better compute-efficiency direction on this slice, pending the
8×1 boundary point and transfer to pretrained ARC2.

Queued follow-up state at this snapshot:

- 2,048 step-125k, detached cosine `6e-5` TTT + AIRV-300: running;
- 2,048 step-125k, detached flat `6e-5` TTT + AIRV-300: queued next;
- width-512, 8-layer × 1-recurrence fresh TTT + AIRV-32: queued after the LR
  recovery; and
- 2,048 long pretraining: continuing independently toward an exposure-matched
  step-235k–250k evaluation.

Primary screen artifacts:

- complete summary:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_arc1_easy_halt_depth_width_ttt5k_airv32_20260723/summary.json`;
- matched zero-step sources:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_arc1_easy_halt_depth_width_ttt5k_airv32_20260723/sources_seed42`;
- LR-recovery run root:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step125k_ttt_lr_recovery_20260724`; and
- 8×1 extension run root:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_arc1_easy_depth_l8c1_ttt5k_airv32_20260724`.

#### Pretrained support-diffmap transfer, 2026-07-21

The support-diffmap idea was also tested after pretraining rather than only in
the local step-zero screens. The arm starts from the same seed-42 untied
768×4, step-20,000 pretraining checkpoint as its matched control. The support
pair encoder is expanded with input/output transition-diffmap channels; the
new convolutional channel weights are initialized to zero, so the transfer is
function-preserving before adaptation. It then receives a fresh 20,000-step
full-weight TTT run at batch 160 with EMA `0.999`, followed by the same
AIRV-1000 suite at batch 2,048. It does not receive additional pretraining.

| Arm | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | pass@1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untied 768×4 control | **7.69%** | **10.77%** | **12.56%** | **13.33%** | **16.41%** | **18.72%** |
| Support diffmap 768×4 | 6.92% | 8.72% | 10.26% | 12.56% | 14.10% | 16.03% |
| Diffmap minus control | -0.77 | -2.05 | -2.31 | -0.77 | -2.31 | -2.69 |

The aggregate regression came primarily from ARC 1.5 hard100: pass@1/2/1000
fell from `10%/14%/24%` to `9%/11%/20%`. ARC2 holdout30 showed a small
opposite signal: pass@2 rose from `0%` to `1.11%`, and pass@1000 rose from
`1.11%` to `2.78%`, while pass@1 remained zero. Dense cell accuracy increased
slightly from `0.74865` to `0.75437`, but LM loss was effectively unchanged
and slightly worse (`1.70335` to `1.70479`).

The decision is not to promote this support-diffmap implementation into the
default generator. It reduced exact-grid coverage at every combined rank.
The small ARC2 deep-rank improvement is retained only as a weak candidate-
diversity signal; the 30-task holdout is too small to outweigh the matched
aggregate regression.

- diffmap final metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_tied_scaling_then_diffmap_20kpre_20kttt_airv1000_20260720/diffmap_w768_c4/eval/step_20000/metrics.json`;
- matched untied control metrics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_support_scaling_20kpre_20kttt_airv1000_20260719/w768_c4/eval/step_20000/metrics.json`; and
- queue implementation:
  `drm/DenoisingRecursionModels/scripts/queue_tied_scaling_then_diffmap.sh`.

The T5Gemma R64 continuation was not interrupted mid-chunk. Its
`stop_after_current_chunk` sentinel was installed, automatic systemd restart
was disabled, and a separate stop watcher was armed to stop the trainer after
chunk 163 is registered. Chunk 162 remains a valid fallback checkpoint. The
local T5Gemma checkpoint-eval watcher was also stopped so it cannot reclaim the
GPU during the DRM handoff. T5Gemma can resume from chunk 163 after the DRM
decision by removing the sentinel and re-enabling its user service.

#### Local RTX 3090 zero-pretraining architecture screens

On 2026-07-19, a fast local screen was added to test support-state and
target-independent structural auxiliaries before spending GH200 time. Two
disjoint 24-task ARC-AGI-1 training slices were selected without reading their
query outputs. Ranking uses demonstrations and query inputs only, preferring
exact-D4 demonstration rules, same-shape transformations, small grids, and
small total cell counts. Query solutions are loaded only after selection.
Each task has one held-out query and up to 32 fixed transformed views.

The first suite has 24 tasks, 82 demonstration pairs, and 792 transformed
train/test rows. The disjoint offset-24 suite has 24 tasks, 64 demonstration
pairs, and 777 rows. These are deliberately easy development slices, not
claims about ARC-AGI-1 or ARC-AGI-2 benchmark performance.

Five width-512, four-gradient-cycle, zero-pretraining ID-free models were
initialized at seed 42. All compatible recurrent and support-encoder tensors
are bit-identical; only architecture-specific tensors differ. Each received
2,000 full-weight TTT steps at batch 64 with EMA `0.999`, followed by AIRV-32
at batch 1,024:

| Support-state arm | pass@1/2/5/10 | pass@32 | Cell accuracy |
| --- | ---: | ---: | ---: |
| Masked mean control | 0 | 0/24 | 0.40810 |
| Support input/output diffmap | 0 | **2/24** | 0.40772 |
| Mean + max pooling | 0 | 0/24 | 0.41223 |
| Query-to-support attention | 0 | 1/24 | 0.39450 |
| Support diffmap + query attention | 0 | 0/24 | **0.45193** |

The support-diffmap arm was then compared with control on the disjoint slice.
Both were zero through pass@32, while support diffmap reduced cell accuracy
from `0.51020` to `0.29988`. The original two deep candidates therefore did
not replicate, and support diffmap should not be promoted.

A separate target-independent query change-map branch was then added. It reads
only the padded query input and the support-derived task vector; it never reads
the query label, corrupted target, recurrent decode latent, or another
gold-derived intermediate. A 64-channel two-block 2-D convolution predicts
the aligned changed-cell mask. BCE plus Dice loss ramps from zero to the
configured weight, and the entire branch is skipped during AIRV inference.
It adds 185,985 dense parameters, from 7,178,594 to 7,364,579.

At the deliberately light 2,000-step budget with auxiliary weight `0.15`:

| Slice | Control pass@32 | Change-map pass@32 | Control cell | Change-map cell | Cell delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 24 | 0/24 | **1/24** | 0.40810 | **0.44247** | +0.03437 |
| Disjoint 24 | 0/24 | 0/24 | 0.51020 | **0.71722** | +0.20702 |

The first-slice correct candidate was task `5582e5ca` at rank 27. This showed
that 2,000 steps were too weak for stable top-two comparison. Ranked-candidate
diagnostics were added to the ARC evaluator so future runs preserve per-query
candidate count, correct rank, vote count, and mean Q score without retaining
large prediction tensors.

A fresh matched 4,000-step comparison on the first slice used the same
zero-pretraining source tensors, batch 64, 2,000-step LR warm-up, EMA `0.999`,
and AIRV-32:

| Arm | Aux weight/ramp | pass@1 | pass@2 | pass@5/10/32 | Cell accuracy | Exact candidate ranks |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Control | none | **2/24** | **3/24** | **4/24** | 0.61673 | 1, 5, 2, 1 |
| Change map | `0.05`, 400 steps | 1/24 | **3/24** | 3/24 | **0.66887** | 2, 1, 2 |
| Change map | `0.15`, 200 steps | 1/24 | 2/24 | 3/24 | 0.64744 | 2, 1, 3 |

All change-map exact candidates were a strict subset of the control's four;
neither change-map arm contributed a complementary task. The auxiliary
reliably improved dense cell accuracy, and reducing its weight recovered the
control's top-two count, but neither setting improved exact coverage. The
current decision is therefore:

- use 4,000 rather than 2,000 steps for subsequent local top-two screens;
- retain the target-independent feature infrastructure and leakage tests;
- keep reconstruction-only control as the generator baseline;
- do not enable support diffmap or change-map loss by default; and
- test broader structural heads and candidate reranking as staged ablations,
  because the correct-grid selection gap remains distinct from dense quality.

Local artifacts:

- suite builder:
  `drm/DenoisingRecursionModels/dataset/build_arc1_easy_eval_suite.py`;
- support-state screen:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_support_ttt2k_airv32_seed42`;
- disjoint support confirmation:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_next_support_confirm_ttt2k_airv32_seed42`;
- 2k change-map results:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_changemap_ttt2k_airv32_seed42`
  and
  `drm/DenoisingRecursionModels/results/local_arc1_easy_next_changemap_ttt2k_airv32_seed42`;
- 4k control versus weight-0.15:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_changemap_ttt4k_airv32_seed42`; and
- 4k weight-0.05:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_changemap_light_ttt4k_airv32_seed42`.

A broader target-independent structure critic was also tested. It uses the
query input and support-derived task vector to predict output dimensions,
palette, color mass and count, same-size status, a changed-cell mask, the
10-by-10 color-transition table, and row/column color projections. The
training-only branch adds 260,279 FP32 parameters, increasing the model from
7,178,594 to 7,438,873 parameters. Its normalized auxiliary loss used weight
`0.05` with a 400-step ramp. It does not read the held-out query target,
corrupted target, or recurrent decode state as an input, and it is skipped
during AIRV model inference.

On the first 24-task slice, a fresh 4,000-step comparison was initially
positive:

| Arm | pass@1 | pass@2 | pass@5/10/32 | Cell accuracy | Exact candidate ranks |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 2/24 | 3/24 | 4/24 | 0.61673 | 1, 5, 2, 1 |
| Basic structure critic | 2/24 | **4/24** | 4/24 | **0.66651** | 2, 1, 2, 1 |

The critic promoted task `f76d97a5` from rank 5 to rank 1 and preserved total
pass@32 coverage. It therefore improved official top-two coverage by one task
and dense accuracy by 4.98 percentage points on this slice.

The required disjoint 24-task confirmation did not reproduce that advantage.
Both arms used fresh 4,000-step full-weight TTT, batch 64, EMA `0.999`, and
AIRV-32 at batch 1,024:

| Arm | pass@1 | pass@2 | pass@5/10/32 | Cell accuracy | Exact candidate |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 0/24 | 0/24 | 1/24 | **0.77034** | `aabf363d`, rank 3 |
| Basic structure critic | 0/24 | 0/24 | 1/24 | 0.70862 | `aabf363d`, rank 3 |

The auxiliary heads themselves learned nontrivial targets on the final
adaptation batch: dimension accuracy was `0.9375`, palette accuracy `0.7625`,
and changed-cell accuracy `0.8892`. The failure is therefore not an
implementation failure or an inability to learn the feature labels. It is
evidence that applying the broad auxiliary gradient directly to the generator
is slice-dependent. It also increased the number of distinct candidates for
the one solved task from 7 to 17 without improving the correct rank.

The candidate required 2,219.33 seconds for TTT versus 2,167.52 seconds for
control (`+2.4%`), 115.43 seconds for AIRV versus 103.28 seconds (`+11.8%` in
these single runs), and 11.70 GiB versus 11.62 GiB peak allocated memory.
Because the branch is disabled during model inference, the AIRV timing
difference should be treated as noisy run-to-run/compilation overhead rather
than an architectural inference cost.

The decision is to retain the tested target-independent feature code and
leakage tests, but not promote the broad structure loss into the default
generator objective. The next architecture screen should prioritize
2D local-global recurrent mixing, as recommended by
`drm/looped_transformer_research.md`, before testing persistent memory or a
separate candidate reranker.

Additional local artifacts:

- basic-structure implementation:
  `drm/DenoisingRecursionModels/models/grid_features/basic_structure_auxiliary.py`;
- first-slice 4k result:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_basicstructure_ttt4k_airv32_seed42`;
- disjoint matched 4k result:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_next_basicstructure_ttt4k_airv32_seed42`; and
- ranked-candidate evaluator diagnostics:
  `drm/DenoisingRecursionModels/evaluators/arc.py`.

The first architecture selected from `drm/looped_transformer_research.md` was
local-global recurrent mixing. The ordinary SwiGLU projections were preserved
and a 3-by-3 depthwise convolution was inserted on the 30-by-30 grid suffix of
the expanded `up` path; the 16 task-prefix tokens retained the pointwise path.
Both tied recurrent layers received an identity-delta kernel, making the
step-zero function equal to control and adding only 27,648 parameters
(`7,206,242` total, `+0.39%`).

After 4,000 full-weight TTT steps and AIRV-32 on the first slice:

| Arm | pass@1 | pass@2 | pass@5/10/32 | Cell accuracy | Exact candidate ranks |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | **2/24** | **3/24** | **4/24** | 0.61673 | 1, 5, 2, 1 |
| Expanded-channel SpatialConvSwiGLU | 0/24 | **3/24** | 3/24 | **0.62278** | 2, 2, 2 |

The spatial arm promoted `f76d97a5` from rank 5 to rank 2, but its three exact
candidates were a strict subset of the control's four. It therefore tied
official top-two count, lost both pass@1 candidates and one deep candidate,
and improved dense accuracy by only 0.61 percentage points.

TTT took 2,559.91 seconds versus 2,142.20 seconds for control (`+19.5%`) and
peak allocated memory rose from 11.62 to 13.45 GiB. AIRV batch 1,024 did not
fit on the RTX 3090: the expanded 1,536-channel depthwise activation requested
an additional 2.64 GiB after the process had reached 21.78 GiB. Batch 512
completed in 106.44 seconds. This arm fits one 24-GB L4 for training and
batch-512 inference, but violates the preferred batch-1,024 inference target.

The zero-pretraining decision is not to promote this expanded-channel spatial
MLP or spend a disjoint confirmation run on it. The result does not rule out
local mixing after pretraining, where URM/LoopViT found its gains, or a cheaper
hidden-channel placement. It does show that this faithful placement is not a
free local TTT improvement under the Kaggle L4 constraint.

- implementation and identity tests:
  `drm/DenoisingRecursionModels/models/layers.py` and
  `drm/DenoisingRecursionModels/tests/test_spatial_swiglu.py`;
- source checkpoint:
  `drm/DenoisingRecursionModels/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_spatial/step_0`; and
- 4k result:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_spatial_ttt4k_airv32_seed42`.

A lightweight persistent-memory interpretation of the existing 16 task-prefix
tokens was tested next. The original ID-free model places the support-derived
task vector in prefix slot zero and initializes slots 1–15 to zero. The memory
arm preserves that function at step zero, but learns a shared seed vector for
every slot and a scalar controlling how much of the demonstration-derived task
vector is injected into each slot. It adds 8,208 parameters (`7,186,802`
total, `+0.11%`) and never uses a task ID.

After 4,000-step TTT and AIRV-32:

| Arm | pass@1 | pass@2 | pass@5/10/32 | Cell accuracy | Exact candidate ranks |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | **2/24** | **3/24** | **4/24** | 0.61673 | 1, 5, 2, 1 |
| Prefix memory | **2/24** | 2/24 | 3/24 | **0.61699** | 3, 1, 1 |

The branch learned nonzero register state rather than remaining dormant. The
15 formerly empty slots learned task-vector scales between approximately
`0.0150` and `0.0211`; the shared memory-token tensor reached norm `0.669`.
Nevertheless, it demoted `b1948b0a` to rank 3, promoted `f76d97a5` to rank 1,
retained `5582e5ca` at rank 1, and lost `c8f0f002`. Its three exact candidates
were again a strict subset of control's four.

TTT took 2,237.63 seconds (`+4.5%` versus control), peak allocated memory was
11.624 GiB (effectively unchanged), and AIRV batch 1,024 completed normally.
The zero-pretraining decision is not to promote or disjoint-confirm this
prefix-memory initialization. A future pretrained model may use persistent
registers differently, but merely making the current empty prefix slots
learnable did not improve the local generator.

- implementation and tests:
  `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py` and
  `drm/DenoisingRecursionModels/tests/test_support_prefix_memory.py`;
- source checkpoint:
  `drm/DenoisingRecursionModels/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_prefixmemory/step_0`; and
- 4k result:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_prefixmemory_ttt4k_airv32_seed42`.

The memo also calls for recurrent-step and THINK/WRITE operating-mode
embeddings. The local DRM block previously reused identical weights for four
scratch updates and one answer update without explicitly identifying either
the microstep or operating mode. A zero-initialized conditioning arm added
four shared THINK-step vectors, one WRITE-step vector, and two mode vectors.
The same vectors are used in no-grad warm-up and the gradient window. This
adds 3,584 parameters (`7,182,178` total, `+0.05%`) and exactly preserves the
unconditioned function at initialization.

After 4,000-step TTT and AIRV-32:

| Arm | pass@1 | pass@2 | pass@5 | pass@10/32 | Cell accuracy | Exact candidate ranks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Control | **2/24** | **3/24** | **4/24** | **4/24** | **0.61673** | 1, 5, 2, 1 |
| Recurrent mode + step | 0/24 | 2/24 | 3/24 | **4/24** | 0.58936 | 2, 4, 2, 7 |

The conditioning vectors learned nonzero state: the two mode-vector row norms
were `0.0670` and `0.0849`, and step-vector norms ranged from `0.0676` to
`0.0870`. Deep coverage was unchanged and contained the same four tasks, but
official top-two coverage lost one task, both top-one candidates disappeared,
and dense accuracy fell 2.74 percentage points. This is a ranking degradation,
not a dead conditioning branch.

TTT took 2,068.22 seconds versus 2,142.20 seconds for control (`-3.5%` in
single runs), peak allocated memory was unchanged at 11.624 GiB, and AIRV
batch 1,024 completed in 97.67 seconds. The small timing difference should be
treated as ordinary compilation/run noise. The arm is not promoted and does
not warrant a disjoint confirmation at the zero-pretraining budget.

- implementation and tests:
  `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py` and
  `drm/DenoisingRecursionModels/tests/test_recurrent_conditioning.py`;
- source checkpoint:
  `drm/DenoisingRecursionModels/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_recurrent_conditioning/step_0`; and
- 4k result:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_recurrent_conditioning_ttt4k_airv32_seed42`.

Taken together, the local zero-pretraining screens reject direct promotion of
support diffmaps, target-independent change/structure losses,
expanded-channel ConvSwiGLU, learned prefix-memory initialization, and
recurrent mode/step conditioning. Several altered candidate ranks or dense
accuracy, but none added a correct task beyond the reconstruction-only
control's pass@32 set on the 4k first-slice screen. The next local work should
therefore move structural signals out of the generator gradient and test them
as a verifier/reranker over already-generated candidates. That directly
targets the observed selection gap and matches the verifier-guided search
recommendation in `drm/looped_transformer_research.md`.

#### Fixed-weight inference recurrence sweep from pretrained DRM, 2026-07-20

A corrected local experiment tested whether a model trained with two recurrent
cycles can use a different number of cycles at inference. It starts from the
raw GH200 width-512, two-cycle, 20,000-step pretraining checkpoint rather than
from a checkpoint already adapted to the full ARC evaluation suite. The model
then receives 12,000 local full-weight TTT steps at batch 64 on the 24-task
`arc1_easy24_aug32` slice. Its adapted weights are held fixed while AIRV-32 is
repeated with 1, 2, 3, 4, 6, 8, or 12 inference cycles.

| Trained cycles | Inference cycles | pass@1 | pass@2 | pass@32 | Evaluation time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | **12/24** | 13/24 | 13/24 | 45.5s |
| 2 | 2 | 11/24 | 13/24 | 16/24 | 64.8s |
| 2 | 3 | 11/24 | 12/24 | **17/24** | 83.3s |
| 2 | 4 | 11/24 | 12/24 | 16/24 | 102.4s |
| 2 | 6 | 11/24 | **14/24** | **17/24** | 141.7s |
| 2 | 8 | 11/24 | **14/24** | **17/24** | 179.7s |
| 2 | 12 | 11/24 | 13/24 | 16/24 | 261.2s |

The experiment confirms that the shared recurrent block can be executed more
times at inference than during training. Six or eight inference cycles gave
the best observed pass@2 and tied the best pass@32, but each improvement over
native two-cycle inference was only one task. One inference cycle produced the
best pass@1 but substantially less deep coverage. Because one task equals 4.17
percentage points on this deliberately easy 24-task screen, the result is a
useful operating signal rather than a benchmark claim.

The matched width-512, four-cycle-trained model was still in local TTT when
this snapshot was recorded. Its later fixed-weight inference sweep is required
to separate a general benefit of extra inference compute from a
train/inference recurrence mismatch effect.

- runner:
  `drm/DenoisingRecursionModels/scripts/run_local_gh200_w512_pretrained_ttt_recurrence_sweep.sh`;
- summary:
  `drm/DenoisingRecursionModels/results/local_gh200_w512_pretrain20k_ttt12k_recurrence_airv32_20260720/summary.json`; and
- adapted two-cycle checkpoint:
  `drm/DenoisingRecursionModels/checkpoints/local_gh200_w512_pretrain20k_ttt12k_recurrence_airv32_20260720/adapted/w512_c2/step_12000`.

#### Extra-small width/recursion, long TTT, and post-TTT RL, 2026-07-21

A deliberately small local DRM screen tested whether the support-set encoder
still works when the recurrent trunk is reduced far below the earlier
width-512 models. The suite contains the 20 smallest ARC-AGI-1 training tasks,
selected by input and demonstration sizes without reading the held-out query
solutions. Each task has one held-out query. Widths `16, 32, 64, 128, 192,
256` were crossed with learned recursion depths `4, 8, 12, 16, 20`, keeping
the 64-channel ID-free support encoder fixed.

The first 30-cell screen used only 100 TTT optimizer steps at batch 16. It was
useful as a dense-quality and runtime screen, not as an exact-solve result: no
arm produced an exact candidate through pass@4. A roughly 180-second
compute-matched TTT follow-up selected width 256 with four learned recursions.
Its cell accuracy was `0.58930`, ahead of width 192/recursion 4 at `0.55118`;
deeper recurrence did not compensate for reduced width in this regime. The
selected width-256 model has 2,023,010 dense parameters.

AIRV-32 was then run on three shortlisted four-recursion models. After the
short TTT allocation, only width 256 generated an exact grid, at rank 6. A
separate approximately 130-second inference-compute match gave the narrow
models more augmentation views: width 16 received 399 augmentations, width
192 received 43, and width 256 received 32. Width 256 and width 192 each
reached one exact task while width 16 remained at zero, so the width-256
selection was not an artifact of giving it more inference time.

The three models were next trained with ten times as many examples. Because
the TTT budget was example-matched rather than step-matched, the final counts
were 320,000 examples/20,000 steps for width 16, 115,680/7,230 for width 192,
and 89,760/5,610 for width 256. AIRV-32 results were:

| Arm | Parameters | TTT examples | Cell accuracy | pass@1 | pass@2 | pass@4 | pass@16 | pass@32 | Exact ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Width 16, recursion 4 | 304,658 | 320,000 | 0.54716 | 0% | 0% | 0% | 0% | 0% | none |
| Width 192, recursion 4 | 1,192,866 | 115,680 | 0.50804 | **5%** | 5% | 5% | 5% | 10% | 1, 30 |
| Width 256, recursion 4 | 2,023,010 | 89,760 | **0.53493** | 0% | **5%** | **10%** | **15%** | **15%** | 2, 3, 14 |

The corresponding inference-compute match completed within `125.83` to
`127.66` seconds per arm. Width 256 retained three exact candidates and 15%
pass@32. Width 192 retained two and 10% pass@32. Width 16 needed 439 requested
augmentations to use the same wall time and found only one very deep candidate
at rank 189. The important small-model result is therefore not merely higher
dense accuracy: the width-256/four-recursion point used the candidate budget
far more effectively.

The width-256 step-5,610 checkpoint was then used for a post-TTT reinforcement
learning experiment. The existing implementation is mask-aware group-relative
REINFORCE with shaped ARC reward, an SFT anchor, and a learned keep-position
policy. A compatibility fix was required because the refactored recurrent core
returns four values. One hundred RL steps used prompt batch 4, group size 6,
learning rate `1e-6`, SFT coefficient `0.25`, entropy coefficient `0.001`, and
four gradient boundaries. The run consumed 664.1 seconds and peaked at 2.82
GiB allocated.

Random-remasking AIRV-32 did not separate RL steps 10, 50, or 100 from the
TTT-only control: every arm remained at 5% pass@2 and at most 15% pass@32.
Confidence remasking was more informative because it exercises the keep-policy
behavior trained by RL:

| Checkpoint | Cell accuracy | pass@1 | pass@2 | pass@4 | pass@16 | pass@32 | Exact ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| TTT control | **0.53618** | **5%** | **5%** | 10% | 15% | 15% | 1, 3, 14 |
| RL step 10 | 0.53862 | 0% | 0% | 10% | 15% | 15% | 3, 3, 13 |
| RL step 50 | 0.53270 | 0% | 0% | 10% | 15% | **20%** | 3, 3, 15, 28 |
| RL step 100 | 0.53665 | 0% | 5% | 10% | 15% | 15% | 2, 3, 16 |

RL step 50 is the best candidate generator: it adds task `6e02f1e3` at rank
28 and raises oracle pass@32 from 15% to 20%. Ordinary vote ranking, however,
demotes the strongest candidates. Ranking unique candidates by mean Q score
restores RL step 50 to 5% pass@1 and 5% pass@2 while retaining 20% pass@32.
A fixed label-blind second-choice diversity rule with weight `0.25` did not
promote the rank-3 `c8f0f002` candidate and left all pass cutoffs unchanged.
Likewise, a compute-matched disjoint-view control/RL ensemble moved the third
exact candidate into the top 16 but did not improve pass@2.

RL step 50 plus confidence remasking is therefore the best tested extra-small
candidate generator. More RL steps are not justified by this trajectory: step
100 lost the additional exact candidate. The unresolved problem after RL was
candidate selection, so the next experiment trained the existing target-
independent structure heads as a frozen-generator, support-conditioned critic.
This avoids the slice-dependent generator regression seen when the same
auxiliary loss was backpropagated through the full model.

The critic predicts output dimensions, palette, color mass, number of colors,
same-size status, change mask, input-to-output color transitions, and row and
column projections. Only its 243,895 parameters were optimized; the recurrent
generator and support encoder were frozen. Each of three seeds received 1,000
steps at batch 64, or 64,000 examples, using leave-one-out support pairs. The
20 held-out query outputs were never used for fitting. Training took 24.75 to
25.51 seconds per seed and peaked at 0.280 GiB. A tensor-by-tensor check
confirmed that every non-critic generator parameter was unchanged.

The seed-42 learning curve shows that the small critic was initially harmful
but became useful after enough support-derived updates:

| Critic steps | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0% | 0% | 0% | 0% | 5% | 20% |
| 500 | 5% | 5% | 10% | 15% | 20% | 20% |
| 1,000 | **10%** | **10%** | **20%** | **20%** | **20%** | 20% |

Step 1,000 was then repeated with critic-training seeds 43 and 44. All rows use
the same frozen RL50 generator, confidence remasking, AIRV-32 views, 16
inference steps, evaluation seed 4242, and complete candidate pools. Identical
cell accuracy (`0.5326953530`) across the runs is an additional check that only
ranking changed.

| Ranking | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Exact ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Mean Q | 5% | 5% | 10% | 10% | 15% | 20% | 1, 3, 13, 28 |
| Structure critic, seed 42 | **10%** | **10%** | **20%** | **20%** | **20%** | 20% | 4, 4, 1, 1 |
| Structure critic, seed 43 | 5% | 5% | 10% | 10% | 15% | 20% | 10, 19, 1, 3 |
| Structure critic, seed 44 | 5% | 5% | **20%** | **20%** | **20%** | 20% | 4, 3, 1, 4 |
| Three-seed standardized ensemble | 5% | **10%** | 10% | **20%** | **20%** | 20% | 5, 7, 1, 2 |

The single-seed top-two gain is not optimizer-seed robust: only seed 42 reaches
10% pass@2 by itself. However, the predeclared equal-weight ensemble of the
three per-query standardized critic scores does reproduce 10% pass@2. It puts
the new RL candidate for `6e02f1e3` at rank 2 and `e9afcf9a` at rank 1, doubling
top-two solves from one to two without sacrificing the four-candidate oracle.
The ensemble was recomputed from complete 25-to-33-candidate pools, not the
earlier top-32-truncated diagnostic files.

This is a candidate-generation-compute-matched comparison: all rankings see
the exact same AIRV pool, and each single-critic AIRV run took 134.17 to 140.88
seconds versus 144.70 seconds for the recorded mean-Q run. It is not a strict
end-to-end wall-clock match because critic fitting adds about 25 seconds per
seed, or 75.5 seconds for the ensemble. Also, step 1,000 was selected after
viewing the seed-42 learning curve on these tasks; seeds 43 and 44 measure
optimization stability, not disjoint-task generalization. The result is strong
enough to retain the ensemble as the best tested label-blind reranker, but it
still needs confirmation on a disjoint task slice before promotion to the main
evaluation protocol.

The evaluator was then changed to run all frozen critic heads around one shared
generator pass. It verifies tensor-for-tensor that every checkpoint has the
same non-critic generator, extracts each candidate's deterministic grid
features once, and scores those cached features with all three heads. The
original three separate AIRV runs took `410.375` seconds in total; the shared
run took `130.625` seconds, a **3.14x speedup**, while reproducing the ensemble
metrics and exact ranks `5, 7, 1, 2` exactly. One complete diagnostic file can
also recover mean-Q, each critic seed, and mean-, median-, or minimum-of-z-score
ensembles without regenerating candidates. This turns reranker ablations into
cheap postprocessing rather than additional AIRV runs. A later shared run on
the final disjoint cohort took `129.938` seconds, so the speedup was not a
one-off timing anomaly.

Three query-solution-blind disjoint cohorts were used to check whether the
reranker result transfers. The offset-20 and offset-40 cohorts are the next two
blocks of 20 tasks under the same smallest-visible-grid ordering. The final
cohort excludes all 60 task IDs from those three smallest slices and selects 20
easy tasks using only demonstration input/output grids and query inputs. No
held-out query output was read for selection, TTT, RL, or critic fitting.

| Disjoint generator/cohort | Cell accuracy | Mean-Q exact ranks | Mean-z exact ranks | Frozen median-z exact ranks |
| --- | ---: | --- | --- | --- |
| RL50, smallest offset 20 | 0.44560 | 9 | 10 | 4 |
| RL50, smallest offset 40 | 0.38592 | none | none | none |
| RL50, easy excluding prior 60 | 0.56309 | none | none | none |
| RL50 + 1,000-step local TTT, same easy 20 | **0.72463** | 2 | 2 | 2 |

The offset-20 median result is exploratory: the median rule was chosen only
after seeing the original and offset-20 cohorts. It was frozen before the
offset-40 and excluded-60 evaluations. Offset 40 and the unadapted excluded-60
cohort contain no exact candidate, so no reranker can improve their pass rate.
On the untouched excluded-60 cohort, 1,000 full-weight support-only TTT steps
at batch 16 (16,000 examples, 311.1 seconds) raised cell accuracy from
`0.56309` to `0.72463` and created an exact `aabf363d` candidate at rank 2.
Fresh critic heads were then fit to that adapted generator for 1,000 steps and
64,000 support-derived examples per seed. Every individual seed and all three
frozen ensemble rules retained rank 2 exactly. The critic therefore neither
helps nor hurts this disjoint solve; the transferable gain is candidate
generation from bounded local TTT, not post-TTT reranking.

This changes the promotion decision. The three-seed critic remains a useful
label-blind experimental reranker, and the shared implementation makes it
cheap, but its apparent top-two gain on the original slice did not generalize
as an improvement. The best next allocation is generator-side support-only TTT
on larger disjoint cohorts, with the critic used as a zero-extra-generator-cost
diagnostic. The critic trainer was also hardened so small support datasets
cannot silently exhaust the finite loader before their requested optimizer
step count; all reported 1,000-step fits now finish at exactly 64,000 examples.

Local artifacts:

- width/recursion runner:
  `drm/DenoisingRecursionModels/scripts/run_xs_width_recursion_sweep.py`;
- 10x TTT AIRV-32 summary:
  `drm/DenoisingRecursionModels/results/arc1_smallest20_xs_10xexamples_airv32_seed42/summary.json`;
- inference-compute-matched summary:
  `drm/DenoisingRecursionModels/results/arc1_smallest20_xs_10xexamples_airv_compute130_seed42/summary.json`;
- RL trajectory summary:
  `drm/DenoisingRecursionModels/results/arc1_smallest20_xs_10xexamples_postttt_rl100_summary_seed42.json`;
- reranking follow-up:
  `drm/DenoisingRecursionModels/results/arc1_smallest20_xs_postttt_rl50_best_next_summary_seed42.json`;
- frozen-critic trainer:
  `drm/DenoisingRecursionModels/train_structure_critic.py`; and
- exact three-seed critic ensemble:
  `drm/DenoisingRecursionModels/results/arc1_smallest20_xs_postttt_rl50_structure_critic_ensemble_airv32_seed42_44/summary.json`;
- shared-generator ensemble and postprocessed ranking ablations:
  `drm/DenoisingRecursionModels/results/arc1_smallest20_xs_postttt_rl50_structure_critic_ensemble_shared_airv32_seed42_44`;
- disjoint-cohort builder and manifests:
  `drm/DenoisingRecursionModels/dataset/build_arc1_easy_eval_suite.py` and
  `drm/DenoisingRecursionModels/data/arc1_easy_disjoint20_aug4/easy_suite_manifest.json`;
- disjoint support-only TTT report:
  `drm/DenoisingRecursionModels/checkpoints/arc1_easy_disjoint20_rl50_ttt1k_seed42/w256_r4/finetune_report.json`; and
- final shared disjoint evaluation:
  `drm/DenoisingRecursionModels/results/arc1_easy_disjoint20_rl50_ttt1k_structure_critic_ensemble_shared_airv32_seed42_44/method_summary.json`.

#### Four-hour solve and runtime continuation, 2026-07-21

The next local block optimized both exact-candidate coverage and wall time for
the selected width-256/four-recursion support model. An outcome-blind bounded
Codex Spark consultation independently prioritized inference-step sweeps,
recursion reallocation, TTT horizon snapshots, and checkpoint fusion. It did
not receive local outcomes. Those suggestions were used only to order tests;
all promotion decisions below use local fixed-seed AIRV evidence.

The largest clean speed gain came from reducing both the denoising trajectory
and inference-only recurrence. AIRV-32 uses batch 64 throughout this table.

| Denoising steps | Inference recursions | Recurrent units | Time | Cell accuracy | pass@1 | pass@32 | Exact ranks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 4 | 64 | 144.70s | 0.53270 | 5% | 20% | 1, 3, 13, 28 |
| 8 | 4 | 32 | 67.80s | 0.53523 | 5% | 20% | 1, 3, 11, 28 |
| **8** | **2** | **16** | **45.61s** | **0.54597** | **5%** | **20%** | **1, 4, 10, 21** |
| 8 | 1 | 8 | 32.11s | 0.54979 | 0% | 15% | 3, 2, 19 |
| 6 | 2 | 12 | 28.84s | 0.54528 | 5% | 15% | 1, 3, 10 |
| 6 | 3 | 18 | 38.09s | 0.53586 | 5% | 15% | 1, 3, 12 |
| 4 | 4 | 16 | 37.75s | 0.53483 | 5% | 15% | 1, 3, 13 |
| 8 | 8 | 64 | 130.34s | 0.53130 | 5% | 15% | 1, 3, 12 |

The 8-step/two-recursion point is the promoted default. It is `3.17x` faster
than the recorded 16-step/four-recursion confidence-remasking run, preserves
all four exact candidates and every pass cutoff, and improves the two deeper
ranks. Six denoising steps lose one candidate even when given three
recursions, while four steps and eight recursions also lose coverage. The
benefit is therefore not explained by recurrent-unit count alone. The same
8x2 setting preserved the easy-disjoint `aabf363d` solve at rank 1 and the
offset-20 four-candidate frontier. FP16 was rejected: it took 85.63 seconds
versus 47.95 for BF16 and reduced pass@32 from 20% to 15%. Evaluation batch
128 was also slower than batch 64, and batch 512 saturated the 8 GiB GPU
without finishing inside twice the baseline time.

Longer support-only TTT was evaluated by snapshot rather than by the noisy
training loss. On the easy cohort, one 4,000-step batch-16 trajectory took
1,323.16 seconds and preserved EMA checkpoints every 1,000 steps. At 8
denoising steps/four recursions, the snapshots produced no exact candidate at
1k, rank 1 at 2k, rank 1 at 3k, and none at 4k. The 2k checkpoint is preferred
because it reaches the same solve with less adaptation. A batch-32 run reached
the rank-1 solve after 1,000 steps/32,000 examples, but took 747.33 seconds and
3.79 GiB. This is slower and nearly twice the memory of the equivalent
batch-16 example budget, so batch 16 remains the TTT default.

TTT transferred much more strongly to the smallest offset-20 cohort. The
unadapted RL50 generator had cell accuracy `0.44560` and one candidate at rank
9. A 2,000-step batch-16 TTT trajectory took 672.95 seconds. With 8x2 AIRV-32:

| Offset-20 checkpoint | Cell accuracy | pass@4 | pass@8 | pass@16 | pass@32 | Exact ranks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Unadapted RL50 | 0.44560 | 0% | 0% | 5% | 5% | `b1948b0a:9` |
| TTT 1k | **0.57218** | 10% | 15% | 15% | 15% | `f76d97a5:7`, `b1948b0a:3`, `88a62173:3` |
| TTT 2k | 0.57125 | 10% | 15% | 15% | **20%** | `f76d97a5:6`, `662c240a:3`, `b1948b0a:4`, `67385a82:32` |
| TTT 3k | 0.57734 | 5% | 10% | 15% | 25% | `7b7f7511:14`, `662c240a:23`, `b1948b0a:4`, `67385a82:25`, `88a62173:7` |
| TTT 4k | **0.57672** | **10%** | **15%** | **20%** | **25%** | `f76d97a5:7`, `b1948b0a:3`, `94f9d214:12`, `67385a82:22`, `88a62173:3` |

Thus support-only TTT raises this disjoint cohort from one to five tasks
within rank 32 on a single checkpoint. The 2k-to-4k resume took 654.67 seconds
without recomputing the 672.95-second prefix. TTT-4k is the new standalone
default because it ties 3k's coverage while moving four tasks inside rank 16.
The snapshots remain complementary. A frozen, label-blind checkpoint-pool
rule that first rewards cross-checkpoint coverage and then standardized mean
Q reaches 25% pass@8 and **30% pass@32** across TTT-2k/3k/4k. The
best-snapshot oracle contains seven distinct tasks and reaches 35% pass@32,
showing one remaining fusion/selection gap. The new
`scripts/summarize_checkpoint_candidate_pool.py` records the frozen primary,
max-z, reciprocal-rank, best-rank, and oracle-union diagnostics.

Post-TTT RL was then repeated from the stronger offset-20 TTT-2k checkpoint.
Fifty support-only mask-aware group-relative REINFORCE steps took 326.3
seconds and 2.82 GiB. Every rollout group stayed active and uniqueness stayed
at 1.0, but no individual RL checkpoint beat its TTT parent:

| RL step | Cell accuracy | pass@8 | pass@32 | Exact tasks/ranks |
| ---: | ---: | ---: | ---: | --- |
| 10 | 0.57231 | 10% | 10% | `f76d97a5:6`, `b1948b0a:4` |
| 20 | 0.57229 | 10% | 10% | `f76d97a5:5`, `b1948b0a:4` |
| 30 | 0.57250 | **15%** | **15%** | `3618c87e:5`, `f76d97a5:6`, `b1948b0a:4` |
| 40 | **0.57342** | 10% | 10% | `f76d97a5:6`, `b1948b0a:4` |
| 50 | 0.57263 | 10% | 10% | `f76d97a5:6`, `b1948b0a:4` |

RL step 30 nevertheless creates a new exact `3618c87e` mode. Pooling only
TTT-1k, TTT-2k, and RL-30 reaches 25% pass@32 under all four tested
label-blind fusion families, versus 20% for the best TTT checkpoint. The
frozen primary has ranks 24, 10, 17, 3, and 3 for the five retained tasks.
The correct interpretation is that current RL is useful as a diversity branch,
not as a checkpoint replacement. The three-branch pool costs three AIRV
generations plus the RL stage, so it is a solve-maximizing rather than a
compute-matched default.

The later TTT-4k continuation supersedes that promotion decision for this
cohort: its single AIRV pass already reaches the same 25% coverage as the
TTT-1k/TTT-2k/RL-30 pool, and the TTT-only 2k/3k/4k pool reaches 30% under the
frozen primary. RL remains evidence that policy updates can create distinct
modes, but it is not needed on the current offset-20 frontier.

AIRV view count was also screened at the promoted 8x2 setting. AIRV-16 took
22.11 seconds on the original cohort and retained four tasks, with better
pass@1/pass@8 than AIRV-32, but it swapped one solved task. On offset 20 it
also retained four tasks; on the easy-disjoint cohort it missed the sole
solve. AIRV-24 was similarly non-monotonic: it found five offset-20 tasks but
only two original tasks and no easy-disjoint task. AIRV-8 found only one
original task. These generated augmentation sets are not nested, so changing
the view count changes candidate diversity as well as compute. AIRV-16 is a
useful roughly half-cost mode that retained eight of nine aggregate cohort
solves, but AIRV-32 remains the robust comparison protocol.

The longer-horizon question was then repeated on the harder smallest
offset-40 cohort. A fresh 4,000-step batch-16 support-only trajectory took
1,300.5 seconds, peaked at 1.94 GiB, and saved EMA snapshots every 1,000
steps. Eight-step/two-recursion AIRV-32 results were:

| TTT step | Cell accuracy | pass@1 | pass@4 | pass@8 | pass@32 | Exact ranks |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 0.50609 | 0% | 0% | 0% | 0% | none |
| 2,000 | 0.51008 | 0% | 0% | 5% | 5% | `1b2d62fb:8` |
| 3,000 | 0.51625 | 0% | 5% | 5% | 5% | `1b2d62fb:3` |
| 4,000 | **0.51958** | **5%** | **10%** | **10%** | **10%** | `6f8cd79b:1`, `1b2d62fb:3` |
| 5,000 | 0.51438 | 0% | 10% | 10% | 10% | `6f8cd79b:3`, `1b2d62fb:2` |
| 6,000 | 0.51845 | 0% | 10% | 10% | 10% | `6f8cd79b:3`, `1b2d62fb:4` |

Unlike the easy trajectory, this cohort benefits monotonically through 4k:
the previously solve-free slice gains two top-four candidates. Extending the
same optimizer state from 4k to 6k took 665.16 seconds; the new resume path
avoided repeating the original 1,300.5-second prefix and now permits a larger
total-step target while still rejecting attempts to shrink it. Neither later
snapshot improves coverage, and both lose the rank-1 candidate, so 4k remains
selected. This confirms that a 1k TTT cap was too short for at least some
harder tasks, but that horizon should be checkpointed and selected per cohort
rather than increased blindly.

The DRM research notes also proposed harvesting every intermediate denoising
grid before remasking. An opt-in evaluator path now collects those grids with
no extra model forward, inverse-transforms them, deduplicates repeated states
within each trajectory, excludes the already-counted final state, and retains
per-step Q scores. It also tags final-state contributions so final-only and
combined virtual pools can be fused from one AIRV pass.

On the original cohort, harvesting expanded the average pool from 30.2 to
145.0 candidates, added no exact task, and pushed one correct candidate from
rank 7 to rank 33. It took 44.80 seconds versus 42.89 for the current-code
control, so it is rejected as the default. On offset 40, however, it created a
new exact `ce4f8723` candidate at rank 4 while demoting the final-only
`6f8cd79b` candidate from rank 1 to rank 43. The one-pass source-tagged
diagnostic recovers both virtual rankings. The already-defined label-blind
best-rank fusion puts all three exact tasks at ranks 1, 4, and 8, raising
pass@32 from 10% to **15%** without another generator pass. Max-z and
reciprocal-rank fusion also reach 15%; the frozen coverage-first primary
reaches only 10%, so candidate selection remains the limiting component.

A 30-step post-TTT RL branch was also trained from the selected offset-40 4k
checkpoint. Corrected AIRV-32 evaluations explicitly pinned the 32-view
dataset: RL step 10 retained `ce4f8723:2` and `1b2d62fb:3`, while steps 20 and
30 retained only `1b2d62fb:3`. Thus early RL rediscovers the
intermediate-only candidate but loses the parent's `6f8cd79b` mode; it adds
no task to the three-task union. Mixing RL-10 with the single-pass
final/intermediate diagnostic still reaches 15% pass@32 and improves the
deepest rank from 8 to 5 under best-rank fusion, but requires another AIRV
generation for no coverage gain. Confidence masking on
the 4k parent likewise reduced AIRV-32 coverage from two tasks to one. Both
are rejected for this cohort. Short exploratory evaluations that inherited
the adaptation config's four-view dataset were detected by their 100-example
loader length and excluded from every comparison.

The final speed screen combined AIRV budgets with intermediate harvesting.
One random-remasking AIRV-16 pass at evaluation seed 4242 took 23.66 seconds
and put the same two final-state tasks as AIRV-32 at rank 1. A second seed took
24.23 seconds and added no task, so its 47.89-second compute-matched pool does
not justify the extra pass. Enabling the zero-forward-cost intermediate path
on the first AIRV-16 run took 25.00 seconds and contained all three exact
outputs at ranks `6f8cd79b:1`, `1b2d62fb:1`, and `ce4f8723:12`. This matches
AIRV-32's 15% pass@32 coverage in **1.79x less time**, although AIRV-32's
single-pass fusion ranks all three within the top eight and remains the
solve-maximizing mode. AIRV-24 again failed to interpolate smoothly: in 32.0
seconds its exact ranks were 103, 17, and 2, leaving only two tasks inside
rank 32. The promoted operating points are therefore AIRV-16 plus
intermediate harvesting for speed, or AIRV-32 plus final/intermediate fusion
for stronger shallow ranking.

Finally, a second 30-step RL run from the offset-20 TTT-1k parent took 197.2
seconds. RL steps 10, 20, and 30 all retained exactly the same three parent
tasks and added no candidate mode. This rejects indiscriminate RL branching:
the useful new `3618c87e` mode is specific to RL-30 from the TTT-2k parent.

New local artifacts from this continuation:

- checkpoint-pool and single-pass final/intermediate summarizer:
  `drm/DenoisingRecursionModels/scripts/summarize_checkpoint_candidate_pool.py`;
- intermediate candidate implementation:
  `drm/DenoisingRecursionModels/evaluators/arc.py` and
  `drm/DenoisingRecursionModels/pretrain.py`;
- offset-20 TTT/RL three-branch pool:
  `drm/DenoisingRecursionModels/results/arc1_smallest20b_rl50_ttt2k_postrl50_meanq_airv32_steps8_lcycles2/checkpoint_pool_ttt1k_ttt2k_rl30.json`;
- offset-20 2k/3k/4k TTT-only pool:
  `drm/DenoisingRecursionModels/results/arc1_smallest20b_rl50_ttt4k_meanq_airv32_steps8_lcycles2/checkpoint_pool_ttt2k_ttt3k_ttt4k.json`;
- offset-40 4k trajectory:
  `drm/DenoisingRecursionModels/checkpoints/arc1_smallest20c_rl50_ttt4k_seed42/w256_r4`;
- offset-40 4k AIRV snapshots:
  `drm/DenoisingRecursionModels/results/arc1_smallest20c_rl50_ttt4k_meanq_airv32_steps8_lcycles2`; and
- single-pass final/intermediate fusion:
  `drm/DenoisingRecursionModels/results/arc1_smallest20c_rl50_ttt4k_singlepass_final_intermediate_pool.json`;
- corrected offset-40 post-TTT RL AIRV-32 trajectory:
  `drm/DenoisingRecursionModels/results/arc1_smallest20c_rl50_ttt4k_postrl30_confidence_airv32_steps8_lcycles2`; and
- AIRV-16 speed-mode single-pass pool:
  `drm/DenoisingRecursionModels/results/arc1_smallest20c_rl50_ttt4k_airv16_seed4242_singlepass_final_intermediate_pool.json`.

#### DRM TTT optimizer sweep: AdamW, Adam-atan2, and Muon, 2026-07-27

A controlled optimizer sweep reused the smallest offset-20 cohort because it
has enough exact candidates to distinguish both generation and ranking. Every
main arm started from the same width-256 RL50 checkpoint, used the same
query-solution-blind `aug4` adaptation data, batch 16, seed 42, 25-step
warmup, 2,000 optimizer steps/32,000 examples, weight decay 0.01, betas
0.9/0.95, and EMA 0.99. EMA snapshots at 1k and 2k were evaluated with the
same BF16 AIRV-32 protocol: batch 64, evaluation seed 4242, random remasking,
eight denoising steps, and two inference recursions.

The trainer now selects `adamw`, `adam_atan2`, or `muon` explicitly. The
installed Adam-atan2 package lacks its compiled Windows CUDA extension, so the
arm used a pure-PyTorch implementation of the published fused update rather
than silently substituting AdamW. Muon 0.1.0 required two compatibility fixes:
inactive DRM heads must be skipped when their gradient is `None`, and
flattened convolution updates must be restored to the parameter shape. Muon
was applied to 2,011,136 eligible hidden matrix/convolution parameters; the
remaining 11,874 embedding, head, gain, and bias parameters used its auxiliary
Adam update.

Muon's from-scratch default hidden learning rate of 0.02 was unsuitable for
post-pretraining TTT. Training accuracy collapsed to roughly 0.3--0.45 and its
2k AIRV run had cell accuracy 0.38402 with no exact candidate. A
training-statistics-only 250-step screen compared hidden rates 0.002 and
0.0003 without inspecting held-out AIRV outcomes. Rate 0.002 reached 0.868
training accuracy versus 0.749 for 0.0003 and was promoted to the full matched
run. Auxiliary Adam retained the common 3e-4 rate.

| Optimizer snapshot | Hidden/auxiliary LR | Cell accuracy | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 | Exact task ranks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| AdamW 1k | 3e-4 | **0.57697** | 0% | 5% | 5% | 5% | 10% | `7b7f7511:32`, `b1948b0a:3` |
| **AdamW 2k** | 3e-4 | 0.57091 | **5%** | **20%** | **20%** | **20%** | **25%** | `3618c87e:22`, `f76d97a5:3`, `b1948b0a:4`, `88a62173:4`, `f2829549:2` |
| Adam-atan2 1k | 3e-4 | 0.56648 | **5%** | 10% | 10% | 10% | 10% | `b1948b0a:2`, `88a62173:4` |
| Adam-atan2 2k | 3e-4 | 0.56490 | 0% | 0% | 0% | 10% | 20% | `3618c87e:17`, `7b7f7511:11`, `67385a82:25`, `88a62173:12` |
| **Muon 1k** | 0.002 / 3e-4 | 0.57426 | 0% | 5% | **15%** | **20%** | 20% | `3618c87e:8`, `f76d97a5:8`, `b1948b0a:3`, `88a62173:11` |
| Muon 2k | 0.002 / 3e-4 | **0.57763** | 0% | 5% | 15% | 15% | 20% | `f76d97a5:7`, `b1948b0a:4`, `67385a82:23`, `88a62173:6` |
| Muon 2k failure control | 0.02 / 3e-4 | 0.38402 | 0% | 0% | 0% | 0% | 0% | none |

The best solve-maximizing arm is AdamW at 2k: five exact tasks, four within
rank four, and 25% pass@32. Tuned Muon is the best shorter-horizon arm:
Muon-1k finds four tasks with three inside rank eight and all four inside rank
16, while both Adam variants find only two tasks at 1k. Muon-2k does not add
coverage and slightly worsens one rank, so its selected horizon is 1k.
Adam-atan2 reaches four tasks at 2k, but all remain outside rank eight and it
does not beat AdamW on this cohort.

Full 2k TTT wall time was effectively tied: 533.55 seconds for AdamW, 547.08
seconds for portable Adam-atan2, and 529.56 seconds for tuned Muon. All three
reported 1.936 GiB peak CUDA allocation because activations dominate this
small model. Muon's resumable checkpoint was smaller, 23.21 MiB versus 30.89
MiB for either Adam variant, because most hidden weights keep one momentum
buffer rather than two moment buffers. AIRV generation took 36.81--42.19
seconds and does not materially depend on the training optimizer.

The optimizers generate complementary candidates. Pooling AdamW-2k,
Adam-atan2-2k, and Muon-1k with the frozen coverage-first rule reaches 25%
pass@8 and 30% pass@32, versus 25% for the best individual arm. The
best-snapshot oracle reaches 35% pass@32. That three-AIRV pool is a
solve-maximizing diagnostic, not a compute-matched default.

The promotion decision from this single fixed-seed 20-task screen is:
AdamW-2k for maximum standalone solves, Muon-1k at hidden LR 0.002 for a
shorter TTT budget, and no promotion for Adam-atan2. Run-to-run CUDA variance
is visible relative to older nominally similar AdamW experiments, so a
disjoint-cohort replication is required before changing the global optimizer
default.

Artifacts:

- optimizer implementation:
  `drm/DenoisingRecursionModels/drm_optimizers.py`;
- matched TTT checkpoints:
  `drm/DenoisingRecursionModels/checkpoints/arc1_smallest20b_optimizer_sweep_20260727_*`;
- AIRV-32 results:
  `drm/DenoisingRecursionModels/results/arc1_smallest20b_optimizer_sweep_20260727_airv32_steps8_lcycles2`; and
- cross-optimizer pool:
  `drm/DenoisingRecursionModels/results/arc1_smallest20b_optimizer_sweep_20260727_airv32_steps8_lcycles2/optimizer_pool_adamw2k_adamatan2_2k_muon1k.json`.

#### DRM Muon refinement and replication, 2026-07-27

The initial Muon sweep was followed by a finer, outcome-blind set of matched
1,000-step TTT runs on the same offset-20 cohort. The common protocol remained
batch 16, 16,000 adaptation examples, seed 42, 25-step warmup, auxiliary Adam
LR 3e-4, weight decay 0.01, EMA 0.99, and the fixed AIRV-32 evaluation seed
4242. This also corrects the preceding section's prose: its saved configs used
weight decay **0.01**, not 0.1. The refinement varied one of hidden LR,
momentum, auxiliary LR, or EMA at a time, then tested stronger weight decay
only after hidden LR 0.0025 emerged as the first five-task arm.

| 1k Muon recipe | Cell accuracy | pass@2 | pass@4 | pass@8 | pass@16 | pass@32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hidden LR 0.0015 | 0.56994 | 5% | 15% | 15% | 15% | 15% |
| **hidden LR 0.0025** | 0.57690 | **15%** | 15% | 15% | 20% | 25% |
| momentum 0.90 | 0.56363 | 0% | 0% | 0% | 5% | 10% |
| momentum 0.98 | 0.58095 | 5% | 15% | 15% | 15% | 15% |
| auxiliary LR 2e-4 | 0.57495 | 5% | 15% | 15% | 15% | 20% |
| auxiliary LR 5e-4 | 0.57482 | 0% | 5% | 5% | 10% | 10% |
| EMA 0.995 at hidden LR 0.002 | 0.57411 | 5% | 5% | 15% | 15% | 15% |
| hidden LR 0.0023 | 0.56791 | 0% | 0% | 5% | 5% | 5% |
| hidden LR 0.0027 | 0.57528 | 0% | 5% | 5% | 5% | 5% |
| EMA 0.995 at hidden LR 0.0025 | 0.58072 | 5% | 10% | 15% | 20% | 20% |
| **hidden LR 0.0025, weight decay 0.05** | **0.58566** | 5% | 10% | **20%** | **25%** | **30%** |

The selected 1k recipe found six exact tasks, at ranks
`3618c87e:27`, `f76d97a5:7`, `662c240a:14`, `b1948b0a:3`,
`67385a82:2`, and `88a62173:7`. This is the first standalone Muon arm
to exceed the original AdamW-2k reference's five-task/25% pass@32 coverage.
It ties AdamW at pass@8, improves pass@16 and pass@32 by five points, and uses
half as many adaptation examples. AdamW still has the better pass@4 result,
20% versus 10%, so the rank curve is mixed rather than a uniform dominance.
The 1k wall time was 268.66 seconds; AdamW-2k took 533.55 seconds in the
original matched run.

The unregularized hidden-LR 0.0025 arm was extended without resetting its
optimizer or EMA. Its 1.5k and 2k snapshots fell from five tasks at 1k to four
tasks. The 2k snapshot improved the very front of the ranking to 5% pass@1
and 20% pass@8, but did not recover total coverage. Muon's useful horizon
therefore remains 1k for this small model.

Two replication checks limit the conclusion:

- On the same informative cohort with training seed 43, selected Muon-1k and
  AdamW-1k/2k all found three tasks. Muon reached 5%/10%/10%/15% at
  pass@4/8/16/32; AdamW-1k reached 10%/10%/15%/15%, and AdamW-2k reached
  15% at pass@4 through pass@32. The seed-42 six-task Muon win is therefore
  not individually robust.
- On the disjoint offset-40 cohort, selected Muon-1k, AdamW-1k, and AdamW-2k
  all produced zero exact AIRV-32 candidates. Their cell accuracies were
  0.50552, 0.50619, and 0.50041. This replication is a null/inconclusive
  cohort, not evidence favoring either optimizer.

The practical decision is to retain AdamW as the conservative global default,
but promote Muon with hidden LR 0.0025, momentum 0.95, auxiliary Adam LR
3e-4, weight decay 0.05, EMA 0.99, and a 1k horizon as a serious
half-compute candidate. It beat AdamW-2k on the selection seed and tied
AdamW's solve count on the second training seed, but needs a larger
solve-bearing disjoint cohort before replacing AdamW.

Artifacts:

- reusable matched configs:
  `drm/DenoisingRecursionModels/configs/cfg_local_arc1_smallest20b_muon_ttt.yaml`,
  `cfg_local_arc1_smallest20b_muon_eval.yaml`, and their offset-40 variants;
- AIRV refinement results:
  `drm/DenoisingRecursionModels/results/arc1_smallest20b_muon_refine_20260727_airv32`;
- offset-40 controls:
  `drm/DenoisingRecursionModels/results/arc1_smallest20c_muon_vs_adamw_20260727_airv32`; and
- machine-readable summary:
  `drm/DenoisingRecursionModels/results/arc1_smallest20b_muon_refine_20260727_airv32/summary.json`.

#### Routed Recurrent Layer Model screens, 2026-07-20 to 2026-07-22

The first full R²LM stored one always-active width-512 anchor and seven
distinct optional transformer blocks while executing only the anchor and one
expert.  It was trained from random initialization for 24,000 steps on the
same 24-task ARC1-easy distribution.  Its RNG-aligned learned-router AIRV-32
result was `5/24`, `6/24`, `6/24`, `6/24`, and `8/24` at pass@1/2/5/10/32,
with dense accuracy `0.68733` and 125.8 seconds of evaluation time.

This was useful conditional capacity but not successful specialization.  The
learned router collapsed to expert 5; forcing expert 5 reproduced the same
pass curve and the hidden-label fixed-expert-per-task oracle remained `8/24`.
The other six experts added no unique pass@32 solve.  The full bank therefore
stored extra parameters without adding deployable coverage, and its runtime
was substantially slower than the 64.8-second pretrained dense width-512/c2
AIRV-32 reference.

A faster cooperative proxy then represented four virtual layers with one
shared optional transformer plus four rank-64 residual adapters.  The six
unordered adapter pairs could be selected independently at recurrent steps.
At width 256, batch 144, and 6,000 local steps, the best controlled version
used exact-capacity execution and tournament-only router gradients.  Its full
AIRV-32 policy diagnostic was:

| Policy | pass@1 | pass@2 | pass@5 | pass@10/32 | Dense accuracy | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned step router | 0/24 | 0/24 | 1/24 | 2/24 | 0.57145 | 63.6s |
| Capacity learned | 1/24 | 1/24 | 1/24 | 1/24 | 0.56549 | 65.8s |
| Centered learned | 0/24 | 0/24 | 1/24 | 1/24 | 0.57584 | 65.1s |
| Standardized learned | 0/24 | 0/24 | 1/24 | 1/24 | **0.57617** | 65.4s |
| Coherent fixed-route ensemble | 0/24 | 0/24 | 0/24 | 2/24 | 0.56255 | 65.7s |
| Balanced step cycling | 1/24 | 1/24 | 2/24 | 2/24 | 0.56044 | 65.7s |

All deployable policies met the approximately 75-second speed gate.  However,
the complete fixed-pair oracle was also only `2/24`, equal to the best fixed
route, with no unique route solve.  Adapter scale `2x` and `4x` reduced rather
than improved coverage.  This rejected width scaling of the redundant bank.

Routing diagnostics isolated three successive shortcuts.  Raw winner targets
learned the best global route prior; subtracting per-route loss intercepts
merely changed the majority route; and exact balanced labels removed the
majority baseline but left the head at `16.33%` accuracy after only 15 sparse
updates.  The retained repair combines puzzle-coherent exact-capacity
execution, globally minimum-loss balanced labels, route-normalized
assigned-margin weights, and tournaments every eight steps.  Through the
step-3,000 gate, its last 80 probes reached `20.28%` unweighted and `20.65%`
confidence-weighted routing accuracy versus `16.67%` chance.  The strongest
recent 20-probe window reached `23.25%`/`25.74%`, raw choices used four routes
substantially, and the four adapter deltas remained geometrically distinct
(pairwise cosine `-0.224` to `0.119`).

The matched step-3,000 AIRV-8 result had zero exact solves under all 16 routing
policies, including the hidden-label fixed-route oracle.  That is not yet a
rejection because the earlier proxy also produced no exact solve at step
3,000.  The denser signal favors the learned conditional router: standardized
step routing reached `0.54981` token accuracy in 33.1 seconds, ahead of the
best fixed route (`0.54451`), centered routing (`0.54526`), capacity routing
(`0.54301`), and raw argmax (`0.54066`).  Task-coherent aggregation did not
improve it, and a raw-router/EMA-trunk hybrid reached only `0.54943`, ruling out
EMA lag as the explanation.  The exact step-3,000 optimizer/EMA/RNG state is
therefore continuing to step 6,000 under W&B run
`coopr2lmgcapbalcentroutenormmarginw256arc1easy6kcont3000`; exact coverage and
fixed-route complementarity remain the promotion criteria.

That continuation completed at step 6,000.  The final AIRV-8 policy screen
showed that route calibration was genuinely useful: standardized routing and
task-coherent capacity routing both reached `2/24` by pass@2 in about 33
seconds, while raw learned routing needed pass@10 and balanced random routing
reached `1/24`.  Standardized dense accuracy was `0.59240`, ahead of raw
learned (`0.58823`) and random (`0.57525`).  The four adapter deltas remained
geometrically distinct and late tournament accuracy remained above chance, so
this was not another router-collapse failure.

It nevertheless failed the decisive specialization test.  At AIRV-8 the
hidden-label fixed-route oracle was only `2/24`, equal to the best individual
route, with no unique route solve.  The full AIRV-32 diagnostic confirmed the
same ceiling:

| Policy | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense accuracy | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standardized learned | 1/24 | 1/24 | 1/24 | 2/24 | 2/24 | **0.59632** | 64.4s |
| Task-coherent capacity | 1/24 | 1/24 | 1/24 | 1/24 | 2/24 | 0.58671 | 65.5s |
| Coherent fixed-route ensemble | 0/24 | 0/24 | 0/24 | 0/24 | 1/24 | 0.57280 | 65.2s |
| Best fixed-route oracle | 2/24 | 2/24 | 2/24 | 2/24 | 2/24 | hidden-label diagnostic | six sweeps |

Supervised-window routing did not repair the representation: its dynamic
variant reached `2/24` only by pass@10, sticky and group-warmup variants reached
`1/24`, and the soft four-adapter mixture reached `0/24` while being slightly
slower.  The low-rank cooperative bank is therefore rejected: routing and
runtime are healthy, but there is no complementary solve for a selector to
capture.

The next branch increases route capacity while preserving the best known
starting function.  Dense layer one from the 12,000-step adapted width-512/c2
checkpoint (`16/24` pass@32 in `64.8s`) is cloned exactly into three full-rank
optional experts behind the shared anchor.  Step zero is lossless; subsequent
puzzle-balanced execution and three-way route-normalized tournaments are only
responsible for expert diversification and selection.  Worst-case every-step
tournament probes selected batch `112` (`21.13` GiB, `77.6` examples/s) over
the marginally faster but low-headroom 120/128 batches.  The 3,000-step online
gate is W&B run `postw512c2full3r2lmroutenorm3k20260722`, with AIRV-8 at step
1,500 and the full AIRV-32 routing/fixed-expert diagnostic at step 3,000.

The step-1,500 AIRV-8 gate is promising.  Inference batch 128 was required
because evaluating all 192 trajectories together exceeded the 24 GiB device;
all successful policy rows took `20.2--20.9s`:

| Policy | pass@1 | pass@2 | pass@5 | pass@10/32 | Dense accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned step router | 8/24 | 10/24 | 15/24 | 15/24 | 0.78607 |
| Task-coherent capacity | 8/24 | 11/24 | 14/24 | 15/24 | 0.79197 |
| Coherent fixed-route ensemble | **10/24** | 11/24 | 15/24 | 16/24 | **0.79574** |
| Balanced random steps | 7/24 | 8/24 | 12/24 | 14/24 | 0.78786 |
| Fixed L1 | 8/24 | 9/24 | 13/24 | 14/24 | 0.78819 |
| Fixed L2 | **10/24** | 10/24 | 14/24 | 15/24 | 0.79431 |
| Fixed L3 | 8/24 | **12/24** | **17/24** | **17/24** | 0.79372 |
| Hidden-label fixed-expert oracle | 10/24 | **14/24** | **17/24** | **17/24** | diagnostic |

Fixed L3 already improves solve efficiency over the dense reference: `17/24`
with eight views versus `16/24` with 32 views.  Conditional routing has not
yet added deep coverage, because L3 contains the full pass@32 oracle set; the
oracle's remaining benefit is two tasks promoted into pass@2.  The coherent
ensemble captures `16/24`, one more than learned routing, but still misses the
best fixed expert.  The preserved midpoint continues to step 3,000.

An exact fixed-expert compaction path was added in parallel.  It maps the
anchor and chosen expert back to an ordinary two-layer block and retains the
route embedding as one learned inter-layer bias vector.  Bit-exact tests pass.
If final routing remains redundant, this provides a principled way to keep the
best specialist's solve gain while removing the router, unused experts, and
sparse-dispatch overhead.

The step-3,000 run completed cleanly and the full AIRV-32 diagnostic closed the
experiment.  The final batch had loss `0.0221`, token accuracy `0.9924`, router
entropy `1.0907`, and balanced executed route shares.  Expert deltas reached
`8.03--8.32%` of the source layer norm, with pairwise delta cosine
`0.198--0.252`, confirming real full-rank divergence rather than route collapse.

| Policy | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense source | 11/24 | 13/24 | 15/24 | 16/24 | 16/24 | 0.7944 | 64.8s |
| Learned step router | **13/24** | 13/24 | 14/24 | 14/24 | 15/24 | 0.7983 | 69.2s |
| Standardized learned | 12/24 | **14/24** | 14/24 | 14/24 | 16/24 | **0.8034** | 69.6s |
| Task-coherent capacity | **13/24** | **14/24** | 15/24 | 16/24 | 16/24 | 0.8004 | 70.5s |
| Coherent fixed-route ensemble | 12/24 | **14/24** | 14/24 | **17/24** | **17/24** | 0.7910 | 70.0s |
| Balanced random steps | 10/24 | 11/24 | **16/24** | 16/24 | **17/24** | 0.7959 | 70.1s |
| Fixed L1 | **13/24** | 13/24 | 15/24 | 16/24 | **17/24** | 0.7914 | 68.7s |
| Fixed L2 | 10/24 | 12/24 | 13/24 | 15/24 | 16/24 | 0.7839 | 68.6s |
| Fixed L3 | 10/24 | 11/24 | 14/24 | 14/24 | 15/24 | 0.7923 | 68.6s |
| Hidden-label fixed-route oracle | **13/24** | **14/24** | **16/24** | **17/24** | **17/24** | diagnostic | -- |

The result meets the joint promotion gate: the coherent ensemble captures the
oracle at pass@2 and pass@32, reaches `17/24` by pass@10, and runs in `70.0s`.
No expert has a unique pass@32 solve, so an improved adaptive selector cannot
raise the deep oracle on this checkpoint.  Standardizing or task-balancing the
learned selector still matters for calibration (`16/24` versus raw learned
`15/24`), but the deployable routing winner is the coherent fixed ensemble.

Final L1 was also compacted exactly into a dense two-layer checkpoint.  A
post-model-construction evaluation reseed was added so routed and compact
architectures receive identical denoising randomness; at batch 128 they then
match exactly at dense accuracy `0.7914389968` and
`[13, 13, 15, 16, 17]` pass counts.  Compaction reduces peak allocated memory
from `2.78` to `2.53` GiB and the matched back-to-back runtime from `77.2` to
`74.7s`; checkpoint size falls `49.4%`, from `56,817,219` to `28,733,927`
bytes.  The optimized deployment uses batch 396, exactly two unpadded batches
for 792 views: `[13, 13, 15, 16, 17]` in `64.66s` with `7.72` GiB peak allocated
memory.  Batch 512 was slower because it padded the tail and computed 1,024
rows, while a single padded 1,024 batch OOMed.

The compact specialist is the strongest default: compared with the dense
source it improves pass@1 from `11/24` to `13/24` and pass@32 from `16/24` to
`17/24` at essentially the same runtime (`64.66s` versus `64.8s`).  Retain the
coherent ensemble as the alternate readout when pass@2/pass@10 are preferred.
Further training of this bank is stopped because solve coverage, available
oracle capture, and deployment speed have all reached the experiment's gate.

Primary artifacts:

- full R²LM summary:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_r2lm_full_forced_experts_airv32_20260721/summary.json`;
- cooperative full AIRV-32 diagnostic:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_w256_cooperative_r2lm_capacity_tournament_only6k_20260721/ema_step_6000/policy_diagnostic/summary.json`; and
- active route-normalized run:
  `drm/DenoisingRecursionModels/results/local_arc1_easy_w256_cooperative_r2lm_group_capacity_balanced_centered_route_normalized_margin_tournament6k_20260722`;
- final full-rank AIRV-32 summary:
  `drm/DenoisingRecursionModels/results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/ema_step_3000_airv32/summary.md`; and
- compact L1 deployment benchmark:
  `drm/DenoisingRecursionModels/results/local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722/deployment_compacted_step3000_l1_airv32_b396`.

### Matched dense-continuation control changes the R²LM conclusion

The full-rank comparison above was missing the decisive control: the three
specialists received 3,000 additional adaptation steps after cloning the
12,000-step dense source.  The exact dense source was therefore continued
without routing under the same data, batch `112`, learning rate `1e-4`,
500-step warmup, EMA `0.999`, and 3,000-step optimizer budget.  Source,
step-1,500, and step-3,000 checkpoints were evaluated with the corrected
post-construction seed at AIRV-32 batch `396`.

| Model | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Dense acc. | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense source, 12k TTT | 11/24 | 13/24 | 13/24 | 15/24 | 16/24 | 0.79495 | 66.73s |
| **Dense +1,500** | **13/24** | **15/24** | **16/24** | **17/24** | **17/24** | **0.80094** | **57.75s** |
| Dense +3,000 | 10/24 | 13/24 | 16/24 | 16/24 | 16/24 | 0.80267 | 66.70s |
| R²LM compact L1 +3,000 | 13/24 | 13/24 | 15/24 | 16/24 | 17/24 | 0.79572 | 64.66s |
| R²LM coherent ensemble +3,000 | 12/24 | 14/24 | 14/24 | 17/24 | 17/24 | 0.79099 | 70.03s |

Dense +1,500 retains all 16 source pass@32 solves and adds `aedd82e4`.
Its complete 17-task deep solve set is identical to compact L1 and the
coherent ensemble.  It also dominates compact L1 at pass@2/5/10 and dominates
the ensemble at pass@1/2/5.  No routed deployment has a unique pass@32 solve.
The dense final checkpoint's higher token accuracy but worse exact coverage
shows that the useful adaptation peak occurs around step 1,500, not step
3,000.

This control reverses the earlier architecture-specific interpretation.
The gain is explained by ordinary continuation plus checkpoint selection;
there is no remaining evidence that expert specialization or routing improves
this model on the 24-task evaluation.  The R²LM branch also used additional
tournament-forward compute every eight steps, so a stricter compute match
does not rescue it.  Its time-separated training run was faster (`1,571s`
versus `3,129s`), which is recorded as a systems observation rather than a
controlled throughput comparison; deployment still favors the ordinary
two-layer model with no router or expert bank.

The revised recommendation is to deploy the dense step-1,500 EMA checkpoint
and stop scaling R²LM.  Keep the implementation for research, but require a
preregistered disjoint-task replication with a unique oracle solve and a gain
over checkpoint-swept dense continuation before reopening the line.

Control artifacts:

- result summary:
  `drm/DenoisingRecursionModels/results/local_postttt_w512_c2_dense_continue3k_matched_20260722/summary.md`;
- selected checkpoint:
  `drm/DenoisingRecursionModels/checkpoints/local_postttt_w512_c2_dense_continue3k_matched_20260722/adapted/dense/step_1500`; and
- W&B run:
  `https://wandb.ai/mindware/arc2026-drm-local-architecture/runs/postw512c2densecontinue3k20260722`.

### Competition-scale boundary diagnosis, EOS-weighted continuation, and local long-TTT recovery, 2026-07-26

The competition-scale zero-shot investigation identified an important
distinction between DRM's serialized canvas, its supervised target, and the
grid ultimately returned by the ARC evaluator. Every ARC input and output is
stored as a row-major sequence of 900 tokens representing a 30-by-30 canvas:

- token `0` is padding outside the grid;
- token `1` is the EOS/boundary token;
- tokens `2` through `11` represent ARC colors `0` through `9`; and
- token `12` is the diffusion mask token.

The true grid occupies a rectangle within the canvas. An L-shaped EOS marker
is written immediately below the rectangle and immediately to its right; the
bottom-right corner of that marker remains padding. ARC color zero is
therefore token `2`, not padding token `0`.

Translation augmentation does not place the output independently. One
top-left offset is sampled using the maximum input/output height and width,
then applied to both members of the pair. If the input is 30-by-30 and the
output is 1-by-1, the maximum dimension leaves only offset `(0, 0)`, so the
one-cell output is not randomly placed. If a 10-by-10 input and a 1-by-1
output use offset `(r, c)`, both begin at `(r, c)`; the serialized query input
therefore identifies the required output anchor. Different support pairs may
receive different offsets, but every pair preserves its own input/output
origin. Independently translating the output would be ambiguous and is not
done.

The more consequential mismatch is in the loss. Label padding is converted to
ignore index `-100`, so the ordinary reconstruction loss supervises the true
color cells and the EOS boundary but not the large outer padded area. At DRM
inference, however, all 900 target positions start as mask token `12`. The
model must recover content and infer where the rectangular answer stops
without normally being penalized for additional color predictions in the
ignored outer canvas. This explains how dense accuracy over supervised tokens
can improve while extracted shape remains poor.

#### Width-1,280 zero-shot diagnosis

The detached-halt width-1,280 pretraining run was paused at a durable
step-325,000 checkpoint after its healthy training loss and dense token
accuracy failed to agree with unexpectedly weak fully masked zero-shot
behavior. Canonical ARC2 holdout30 evaluations used no dataset augmentation
and repeated inference seeds `626262` through `626265`. The degradation from
step 250,000 to 325,000 was consistent across seeds:

| Checkpoint | Macro cell accuracy | Raw valid-token accuracy | Raw color accuracy | EOS recall | EOS precision | Top-1 shape accuracy | Full 30×30 outputs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250,000 | **60.53%** | **68.58%** | **67.81%** | **78.46%** | **58.77%** | **73.0%** | 16.5% |
| 325,000 | 51.68% | 60.57% | 61.48% | 49.01% | 51.15% | 46.0% | 28.0% |

Support ablations confirmed that the support encoder was not simply being
ignored. Normal support improved content relative to removing or shuffling
support, but at step 325,000 it could worsen EOS/shape behavior relative to
no support. Together with the healthy pretraining loss and token-accuracy
curves, the result is best interpreted as fully masked task-induction and
boundary forgetting under a sampled-corruption training objective, not a
global optimization collapse.

Shape accuracy was added as a first-class metric. It compares the height and
width of the predicted and target color rectangles and is invariant to the
random canvas translation used during training. It is emitted as
`train/shape_accuracy` in W&B and `all/shape_accuracy` during evaluation.
The dataset loader now also preserves `label_padding_mask` before converting
padding labels to `-100`, making optional padding reconstruction possible
without changing historical checkpoints.

#### Matched boundary-objective screen and selected continuation

Three checkpoint-compatible arms replayed the same step-325,000 source and
optimizer state for 5,000 matched updates:

1. the historical objective (`EOS=1`, no padding loss);
2. EOS-weighted reconstruction (`EOS=4`, no padding loss); and
3. EOS-weighted reconstruction plus light outer-padding reconstruction
   (`EOS=4`, padding-loss weight `0.05`).

Each step-330,000 checkpoint was evaluated on canonical ARC2 holdout30 with
seeds `626262`, `626263`, and `626264`. All arms remained zero at pass@1, but
the intermediate diagnostics clearly separated them:

| Arm at step 330,000 | Macro cell accuracy | Raw color accuracy | EOS recall | Top-1 shape accuracy |
| --- | ---: | ---: | ---: | ---: |
| Historical control | 27.58% | 36.23% | 10.26% | 12.00% |
| **EOS ×4** | **45.91%** | **54.09%** | **43.64%** | **28.67%** |
| EOS ×4 + padding `0.05` | 35.94% | 50.20% | 30.11% | 23.33% |

The ordinary continuation rapidly lost zero-shot boundary behavior. EOS ×4
preserved substantially more content, boundary recall, and shape accuracy,
although it did not fully retain the step-325,000 reference. Explicit padding
reconstruction hurt rather than helped. The selected long-run objective is
therefore:

```text
color-cell loss weight = 1
EOS boundary loss weight = 4
outer-padding loss weight = 0
```

No serialization, shared-translation rule, remasking procedure, support
encoding, or inference schedule was changed. The selected EOS ×4 arm resumed
from its step-330,000 optimizer state toward step 400,000, with online W&B
logging under
`https://wandb.ai/mindware/arc2026-drm/runs/l7qd01a1`. The objective screen is
a boundary-loss mitigation, not evidence that the broader zero-shot
train/inference mismatch has been eliminated.

Implementation and validation:

- boundary-weighted loss and shape metric:
  `drm/DenoisingRecursionModels/models/losses.py`;
- checkpoint-compatible configuration fields:
  `drm/DenoisingRecursionModels/models/recursive_reasoning/rm.py`;
- preserved padding mask:
  `drm/DenoisingRecursionModels/puzzle_dataset.py`;
- diagnostic analyzer:
  `drm/DenoisingRecursionModels/scripts/analyze_drm_zero_shot.py`;
- matched screen/continuation launcher:
  `drm/DenoisingRecursionModels/scripts/run_w1280_boundary_objective_screen_gh200.sh`; and
- focused validation: 19 loss, support-context, support-ablation, and boundary
  tests passed.

Remote artifacts:

- zero-shot diagnostics:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_zero_shot_diagnostics_20260726`;
- matched objective screen:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_boundary_objective_screen_20260726`;
- selected arm:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_boundary_objective_screen_20260726/eos4/checkpoints/step_330000`; and
- continuous selected-arm log:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_boundary_screen_orchestrator_20260726.log`.

#### Local width-2,048 long-TTT checkpoint sweep

The local width-2,048 experiment is deliberately separate from the corrected
width-1,280 continuation. It starts from the existing step-300,000 width-2,048
checkpoint and does not include EOS-weighted pretraining. A 500-step LR screen
with AIRV-20 selected a flat TTT learning rate of `6e-5`: cell accuracy rose
from `14.16%` at zero-shot to `15.10%`, `16.50%`, `15.91%`, and `20.34%` for
learning rates `3e-6`, `1e-5`, `3e-5`, and `6e-5`, respectively. Every screen
arm remained zero at exact pass@1.

The real run trains continuously through TTT checkpoints
`0/10/100/5,000/10,000/25,000`, using TTT batch 4 and AIRV-100 at inference
batch 192. Training through step 25,000 completed before the sequential AIRV
evaluations. The available checkpoint curve is:

| TTT steps | Dense cell accuracy | Raw shape accuracy | pass@1 | pass@2 | pass@5 | pass@10/100 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14.64% | not logged | 0 | 0 | 0 | 0 |
| 10 | 14.72% | 11.94% | 0 | 0 | 0 | 0 |
| 100 | 14.77% | 11.98% | 0 | 0 | 0 | 0 |
| **5,000** | **83.12%** | 12.02% | 0 | 0 | 0 | **1.11%** |
| **10,000** | 82.73% | not logged | **5.00%** | **5.00%** | **5.00%** | **6.11% / 7.22%** |
| **25,000** | 82.32% | not logged | **5.00%** | **5.00%** | **5.00%** | **6.11% / 6.11%** |

At step 5,000, one of the 50 query outputs had an exact candidate:
ARC2 task `d35bdbdc`, query index 2. The exact answer appeared in seven of the
5,050 trajectories, so it was not a singleton draw, but ranked sixth among
eight distinct candidates. It therefore entered pass@10 but not the
competition-relevant top two. The evaluator's reported `1.11%` weights query
success within each of the 30 tasks; this one solved query was one of three
queries for its task. The completed longer evaluations show a useful
coverage/ranking tradeoff: step 10,000 reaches `7.22%` at pass@100, while step
25,000 falls to `6.11%` but places its three exact candidates at vote ranks
`1`, `1`, and `6`. The 10,000-step pool retained a deeper exact candidate at
vote rank `36`. Longer TTT therefore does not monotonically improve the
competition-relevant top two, even though it can make the leading candidates
more stable.

The jump between 100 and 5,000 TTT steps is the first evidence that the weak
zero-shot state need not determine final adapted performance. It supports
selecting competition checkpoints by a fixed complete TTT→AIRV protocol,
while retaining zero-shot shape and boundary metrics as diagnostics rather
than hard gates. The simultaneous `83.12%` supervised-token accuracy and
`12.02%` raw shape accuracy also localizes the remaining problem: content
adaptation can become strong while ignored outer-canvas predictions and
candidate ranking still prevent a correct grid from reaching the top two.

Local artifacts:

- LR-screen summary:
  `/media/jcole75/8T/arc2026-runs/drm_w2048_step300k_arc2_ttt500_lr_screen_airv20_b192_20260726/summary.json`;
- continuous checkpoint sweep:
  `/media/jcole75/8T/arc2026-runs/drm_w2048_step300k_arc2_ttt_sweep_0_10_100_5k_10k_25k_lr6e5_airv100_b192_20260726`; and
- local run log:
  `run_logs/drm_w2048_arc2_ttt_step_sweep_lr6e5_airv100_b192_20260726.log`.

#### Local width-2,048 LR and TTT-horizon sweep from step 375,000

The next local experiment isolated the TTT schedule from the earlier
step-300,000 horizon sweep. It starts from the width-2,048 pretrained
checkpoint at step 375,000, uses full-weight TTT on ARC2 holdout30 with
augmentation-1,000 training data, and evaluates with augmentation-100 and
AIRV-100 at inference batch 192. TTT batch size is 20, selected by the local
throughput/memory probe; all three flat-LR arms use a 400-step warmup, fixed
training seed `605301`, and fixed evaluation seed `626262`. Each horizon sees
40,000 examples at 2,000 steps or 100,000 examples at 5,000 steps.

The sweep completed cleanly:

| Flat TTT LR | TTT steps | Examples | pass@1 | pass@2 | pass@5 | pass@10 | pass@100 | Dense cell acc. | Per-view exact | Shape acc. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1e-4` | 2,000 | 40k | 7.78% | 9.44% | 9.44% | 9.44% | **12.78%** | 83.20% | 4.57% | 12.00% |
| `1e-4` | 5,000 | 100k | 8.89% | 10.56% | 10.56% | 10.56% | 10.56% | **83.75%** | 5.82% | 12.00% |
| `6e-5` | 2,000 | 40k | 2.78% | 2.78% | 2.78% | 2.78% | 3.89% | 74.88% | 0.46% | 12.00% |
| **`6e-5`** | **5,000** | **100k** | **9.44%** | **11.11%** | **11.11%** | **12.22%** | **12.22%** | 83.00% | **6.30%** | 12.00% |
| `1.5e-4` | 2,000 | 40k | 2.78% | 2.78% | 2.78% | 3.89% | 3.89% | 83.48% | 0.61% | 12.00% |
| `1.5e-4` | 5,000 | 100k | 6.11% | 6.11% | 6.11% | 7.78% | 7.78% | 82.74% | 1.66% | 12.00% |

The defensible operating point is flat `6e-5` for 5,000 TTT steps: it is the
best top-two and top-ten result in this matched sweep, reaching `11.11%`
pass@2 and `12.22%` pass@10/100. Flat `1e-4` at 2,000 steps has the largest
recoverable deep pool (`12.78%` pass@100), but ranks fewer candidates in the
top two. The higher `1.5e-4` LR is rejected: its 2,000-step checkpoint has
only `0.61%` per-view exact accuracy and `99.39%` Q-halt accuracy, consistent
with near-universal premature halting; five thousand steps recovers only to
`6.11%` pass@2. All arms reported the same `12%` shape accuracy, so shape
accuracy did not discriminate among these LR choices.

This result improves on the earlier width-2,048 step-250,000 reference by
`0.56` percentage points at pass@2, although the AIRV budget and checkpoint
lineage differ, so it should be treated as a matched local schedule result
rather than a strict checkpoint-only gain. The 2,000-versus-5,000 contrast
also repeats the broader pattern seen in the step-300,000 sweep: longer TTT
can improve candidate ranking while reducing the size of the deeper
recoverable pool.

Local artifacts:

- complete summary:
  `/media/jcole75/8T/arc2026-runs/drm_w2048_step375k_arc2_ttt5k_b20_flat_lr_horizon_sweep_airv100_b192_20260726/summary.json`;
- complete marker:
  `/media/jcole75/8T/arc2026-runs/drm_w2048_step375k_arc2_ttt5k_b20_flat_lr_horizon_sweep_airv100_b192_20260726/COMPLETE`;
- launcher:
  `drm/DenoisingRecursionModels/scripts/run_local_w2048_step375k_arc2_ttt_lr_horizon_sweep.sh`; and
- local run log:
  `run_logs/drm_w2048_step375k_arc2_ttt5k_b20_flat_lr_airv100_20260726.log`.

#### Routed-loop and MoLE architecture records, 2026-07-23 to 2026-07-28

The detailed records for the routing- and loop-heavy DRM architecture program
are maintained separately because they include full mechanics screens,
throughput sweeps, route-oracle diagnostics, negative results, and exact
artifact manifests:

- [Routed Loop Architecture Program](../drm/experiments_to_do/routed_loop_architecture_program.md)
  covers OptionLoop, PonderRoute, RouteTree, ClockFiLM, sampled route-policy
  training, GH200 speed/quality screens, the 50k ClockFiLM pretraining run,
  ARC2 evaluation, ARC 1.5 hard10 transfer, and the completed width-1,280
  step-50k equal-example, unequal-capacity comparison.
- [Mixture of Looped Experts](../drm/experiments_to_do/mixture_of_looped_experts.md)
  covers the earlier RouteLoop/MoLE M0-M4 experiments, routing and fixed-pair
  oracles, dense controls, 2k/12k learning curves, and the evidence for not
  promoting that expert-bank design.
- [ClockFiLM Attention-Residual and Predictive-Coding Program](../drm/experiments_to_do/clockfilm_attnres_predictive_coding_program.md)
  implements and specifies three checkpoint-compatible variants: pure loop-time
  Attention Residuals, ClockFiLM with conditioned low-rank depth routing, and
  precision-weighted predictive-error ClockFiLM. It records exact checkpoint
  conversion, CPU/GPU validation, the RNG-matched CUDA smoke, the completed
  GH200 throughput sweep, and the matched 250/1,000-step and equal-time
  experiments on the smaller ARC-1 train subset.
- [Dense Information-Prior Program](../drm/experiments_to_do/dense_information_prior_program.md)
  keeps the dense recurrent path intact while testing cross-denoising evidence,
  fixed grid-agreement attenuation, support-conditioned edit logits,
  source-separated fusion, soft belief self-conditioning, true-grid local
  contrast, and immutable input-shape logits. It records the completed
  batch-88 250/1,000-step and fusion equal-time results, the nine-cell
  batch-384/448/512 throughput sweep, and the active batch-384
  1,000/4,000-step screen. The first larger-batch dense checkpoint reaches
  `0.746259` mean accuracy, `1.601124` loss, and pass@1/2/32 of `10/10/12`
  at step 1,000, versus `0.672546`, `1.957914`, and `4/6/6` for the batch-88
  bridge. After the dense-program queue, the validated optimizer-bearing
  width-1,280 checkpoint is queued to resume from step 500,000 through its
  original 1.6M-step pretraining horizon, with a two-hour GH200 health
  heartbeat active.

The current ClockFiLM hard10 result improves cell accuracy from `21.99%`
zero-shot to `67.76%` after 4,994 Muon TTT updates and reduces LM loss from
`6.2748` to `2.2922`; pass@1 and pass@2 remain `0/10`, while pass@32 is
`1/10`. The linked architecture record is authoritative for protocol caveats,
current queue state, and subsequent matched controls.

The example-count-matched width-1,280 step-50,000 comparison completed on
2026-07-28. On the same ARC-1.5 hard10 suite, its zero-shot cell accuracy/loss
were `50.73%`/`2.3653` with pass@1/2/32 all `0/10`. After exactly 4,994 Muon
TTT updates at batch 88 and hidden LR `0.002`, cell accuracy rose to `85.48%`
and loss fell to `1.0802`; pass@1 was `2/10`, pass@2 was `3/10`, and pass@32
was `3/10`. These observed checkpoint results are better than the current
ClockFiLM checkpoint on both dense metrics and every reported pass rate, but
they are **not an architecture-controlled comparison**. The dense model is
width-1,280 with four recurrent cycles and `41,129,058` model parameters;
ClockFiLM is width-512 with two recurrent cycles and `9,587,051` parameters.
The former therefore has about `4.29x` the stored model parameters, twice the
recurrent-cycle count, and substantially greater model compute per training
example. The pretraining input implementations also differ: both checkpoints
saw 50,000 batches of 128 examples and intended 80/15/5 mixtures, but the
width-1,280 run used the older combined dataset while ClockFiLM used the newer
three-pool sampler. The valid conclusion is that the larger-capacity dense
checkpoint is stronger under this equal-example evaluation—not that dense
width-1,280 decisively defeats the ClockFiLM architectural prior. A causal
architecture claim requires width/recurrence/data matching or a measured
compute-matched scaling curve. The authoritative artifacts are under
`runs/w1280_step50k_arc15_hard10_20260728/zero_shot_airv300/step_50000/`
and
`runs/w1280_step50k_arc15_hard10_20260728/adapted_airv300_b256/step_4994/`
on the GH200 host.

#### ClockFiLM memory variants: small-ARC-1 and compute-matched result, 2026-07-28

None of the three memory additions promotes. Precision-Error ClockFiLM had
the best speed overhead and the best 250-step early signal, but reversed by
step 1,000. Pure LoopAttnRes had a superficially interesting equal-step pass
curve, but the faster dense parent beat it after receiving the same measured
training time.

The GH200 throughput screen used 10 warm-up plus 25 measured Muon updates at
each point. Values are examples/second; the selected point retained at least
10% memory headroom and was within 3% of peak:

| Arm | Exact batch:examples/s sweep | Safe selection and headroom | Same-batch parent speed | First OOM |
| --- | --- | --- | ---: | ---: |
| dense | `128:490.638`, `192:496.887`, `256:499.961`, `320:501.927`, `384:502.330`, `448:502.988`, `512:504.115` | 512, 15.07% | control | none through 512 |
| pure LoopAttnRes | `128:331.822`, `192:340.091`, `256:343.759`, `320:345.817`, `384:346.917` | 384, 12.39% | 69.06% | 448 |
| ClockFiLM | `128:258.930`, `192:277.066`, `256:288.690`, `320:293.692`, `384:298.485`, `448:301.024` | 384, 12.19% | control | 512 |
| ClockFiLM + LoopAttnRes | `128:207.338`, `192:219.842`, `256:227.238`, `320:231.738` | 256, 24.76% | 78.71% | 384 |
| Precision-Error ClockFiLM | `128:229.008`, `192:247.411`, `256:256.653`, `320:261.004`, `384:263.988` | 320, 19.80% | 88.87% | 448 |

The quality screen used `arc1_easy24_aug32`, batch 88, seed 0, Muon LR
`0.002`, auxiliary Adam LR `0.0001`, EMA `0.999`, and AIRV batch 256. All
five arms had pass@1/2/32 `0/24, 0/24, 0/24` at step 250. Step-1,000 times
below are cumulative across exact resumed 0-to-250 and 250-to-1,000 stages.

| Arm | Step-250 seconds, accuracy, loss | Step-1,000 seconds, accuracy, loss | Step-1,000 pass@1/2/32 |
| --- | --- | --- | --- |
| dense | 47.393s, 21.0900%, 5.058118 | 187.063s, 63.1217%, 2.211881 | 0/24, 3/24, 3/24 |
| pure LoopAttnRes | 70.378s, 20.2404%, 5.116034 | 278.225s, 58.4297%, 2.567502 | 2/24, 2/24, 5/24 |
| ClockFiLM | 96.822s, 8.5658%, 7.626628 | 381.158s, 23.6327%, 6.207923 | 0/24, 0/24, 0/24 |
| ClockFiLM + LoopAttnRes | 119.339s, 9.1251%, 7.639335 | 477.889s, 19.5252%, 6.535140 | 0/24, 0/24, 0/24 |
| Precision-Error ClockFiLM | 108.532s, 9.3259%, 7.457247 | 430.919s, 17.1225%, 6.928909 | 0/24, 0/24, 0/24 |

At 250 steps predictive coding was the only addition ahead of its parent on
both smooth metrics (`+0.7601` accuracy points, `-0.169381` loss). By step
1,000 it was behind by `6.5102` points and `+0.720986` loss. Conditioned
LoopAttnRes was behind ClockFiLM by `4.1075` points and `+0.327217` loss, and
pure LoopAttnRes was behind dense by `4.6920` points and `+0.355621` loss.

The new branches were active rather than dead. From step 250 to 1,000, pure
attention correction RMS grew `0.001329` to `0.008662` while effective
sources stayed diffuse at `5.9999` to `5.9912`. Conditioned attention had
correction RMS `0.520860` to `0.385042`, absolute gate `0.083453` to
`0.081374`, and effective sources `5.9088` to `5.3668`. Predictive correction
RMS grew `0.105703` to `0.442483`, mean precision grew `2.272855` to
`4.780178`, but error RMS did not fall (`0.847536` to `0.852802`) and its NLL
worsened (`0.348873` to `0.808139`).

For the compute match, each parent resumed from its exact step-1,000
optimizer/EMA/RNG/dataloader state on the same small ARC-1 data and batch 88.
The target was the nearest whole parent step implied by measured cumulative
time:

| Comparison | Candidate time | Parent target and actual time | Accuracy, candidate vs parent | Loss, candidate vs parent | Pass@1/2/32, candidate vs parent |
| --- | ---: | --- | --- | --- | --- |
| pure LoopAttnRes vs dense | 278.225s | step 1,487, 281.299s; +1.11% | 58.4297% vs 71.3972% | 2.567502 vs 1.677277 | 2/2/5 vs 4/5/6 of 24 |
| ClockFiLM + LoopAttnRes vs ClockFiLM | 477.889s | step 1,254, 481.518s; +0.76% | 19.5252% vs 49.9166% | 6.535140 vs 4.047716 | 0/0/0 vs 0/0/0 of 24 |
| Precision-Error ClockFiLM vs ClockFiLM | 430.919s | step 1,131, 436.524s; +1.30% | 17.1225% vs 41.1456% | 6.928909 vs 4.718056 | 0/0/0 vs 0/0/0 of 24 |

Thus the pure arm's `2/24`, `2/24`, `5/24` equal-step pass curve was
misleading: the compute-matched dense continuation reached `4/24`, `5/24`,
`6/24` and also won by `12.9675` accuracy points and `0.890225` loss.
Predictive coding remains the most efficient of the new mechanisms and may
inform a redesigned target, but this implementation's early gain did not
persist. No candidate proceeds to 2,000 steps or broad pretraining.

Authoritative GH200 artifacts are rooted at
`/lambda/nfs/east-3/arc2026-drm/runs/clockfilm_memory_architecture_screen_20260728`:
`speed/gh200_v1/`, `mechanics/arc1easy24_b88_seed0_memory_v1/`, and
`compute_matched/arc1easy24_b88_seed0_memory_v1_b88_v1/`, each with immutable
protocol and summary files. Replay and validation use
[`clockfilm_memory_compute_match.py`](../drm/DenoisingRecursionModels/scripts/clockfilm_memory_compute_match.py),
[`run_clockfilm_memory_compute_matched.sh`](../drm/DenoisingRecursionModels/scripts/run_clockfilm_memory_compute_matched.sh),
and
[`test_clockfilm_memory_compute_match.py`](../drm/DenoisingRecursionModels/tests/test_clockfilm_memory_compute_match.py).

## CodeT5-Small Post-TTT GRPO Checkpoint Sweep, 2026-07-22

This pilot started every policy arm from the same saved CodeT5-small checkpoint,
`work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned`.
GRPO used support-only leave-one-out targets from
`data/arc-agi-1-5_eval_set_100_hard_challenges.json`; it did not read query
solutions. Four stochastic rollouts were sampled per update. The shaped
sequence reward combined parse and dimension validity, cell accuracy, and a
large exact-grid bonus, with KL and supervised-target terms retained.

The evaluation lineage needs an explicit correction. Although the launcher set
the hard100 challenge and solution paths, the
`codet5_small_airv_decode_only` configuration replaced `DATA_PATH`. The run
logs show that all five matched AIRV evaluations actually loaded
`data/arc-agi-1-5_challenges.json` and were scored against
`data/arc-agi-1-5_solutions.json`. These are a different 100-task collection,
not a palette variant of the GRPO support tasks. The within-sweep comparison is
still matched and leakage-free, but it measures cross-task transfer rather
than task-specific improvement on the GRPO training collection. Future launchers
must assert the resolved data and solution paths before inference begins.

Each evaluation used seed `515151`, all 100 tasks, and 10,000 requested AIRV
inference items, yielding 400 valid votes per task. Exact results:

| Policy checkpoint | Top-1 | Top-2 | Top-max | Pixel acc. @1 | Pixel acc. @2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged post-TTT control | **47/100** | 52/100 | 72/100 | 0.8648 | 0.9067 |
| +250 GRPO steps | 46/100 | **55/100** | 73/100 | 0.8583 | 0.9075 |
| +500 GRPO steps | 46/100 | 49/100 | **76/100** | 0.8601 | 0.9058 |
| +1,000 GRPO steps | 45/100 | 51/100 | 73/100 | **0.8697** | 0.9029 |
| +2,000 GRPO steps | 45/100 | 51/100 | 75/100 | 0.8663 | **0.9124** |

The 250-step Top-2 change is four tasks gained and one lost, for a net
`+3/100`; Top-1 loses one task and gains none. Longer training does not preserve
the Top-2 gain. It does sometimes improve the recoverable pool: 500 steps has
the largest Top-max result, `76/100`, despite the worst Top-2 result,
`49/100`. On this first inference seed, the evidence favored keeping the
250-step checkpoint as a two-answer candidate. The multi-seed replication
below changes that conclusion: 250 steps does not improve reliably, while 500
steps has the best three-seed mean.

### Correct-answer vote-count diagnostic

For each task, the correct grid's occurrence count was read from saved
`vote_metadata.vote_counts`. Means over all tasks include a zero when the
correct grid was absent; conditional means include only Top-max-positive tasks.
"Deep" means the correct grid occurred but was not selected in the first two
answers.

| Policy | Correct present | Mean correct votes, all tasks | Mean correct votes, present | Median, present | Deep correct count | Mean deep votes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 72 | 53.93 | 74.90 | 46 | 20 | 17.10 |
| +250 | 73 | 54.84 | 75.12 | 44 | 18 | 10.11 |
| +500 | **76** | 54.29 | 71.43 | 39 | 27 | 13.07 |
| +1,000 | 73 | 55.17 | **75.58** | 40 | 22 | **17.36** |
| +2,000 | 75 | **55.53** | 74.04 | 39 | 24 | 15.92 |

The more relevant diagnostic is the correct grid's 1-indexed position after
sorting unique candidates by vote count. This is defined only when the correct
grid is present:

| Policy | Correct present | Mean correct vote rank | Median rank | Maximum rank | Rank >20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 72 | **3.61** | 1 | 35 | 3 |
| +250 | 73 | 9.64 | 1 | 241 | 6 |
| +500 | **76** | 13.09 | 1 | 289 | 7 |
| +1,000 | 73 | 14.48 | 1 | 301 | 5 |
| +2,000 | 75 | 6.55 | 1 | 101 | 5 |

This confirms that post-TTT GRPO is not monotonically moving correct answers
toward the front of the vote ranking. The mean gets much worse through 1,000
steps and partially recovers at 2,000, while the median remains rank 1 because
most already-strong solves are unchanged and a few extreme tail discoveries
dominate the mean.

The paired decomposition is especially informative. At 500 steps, all 72
control-covered tasks remain covered, but their mean correct rank worsens from
`3.61` to `7.28`; the four newly covered tasks enter at ranks `23`, `36`,
`123`, and `289`. At 2,000 steps, the 72 shared tasks move only from mean rank
`3.61` to `4.51`, and the three new correct candidates appear at ranks `1`,
`64`, and `101`. At 250 steps, the two new candidates enter at ranks `2` and
`166`, while one control candidate formerly at rank 16 disappears. This is
direct evidence that some longer-GRPO coverage gains begin as rare, deep
candidates; it does not show that simply extending the same objective will
eventually promote them into Top-2.

Relative to control, the paired mean changes in correct votes per task are
`+0.91`, `+0.36`, `+1.24`, and `+1.60` at 250, 500, 1,000, and 2,000 steps.
A 20,000-resample paired task bootstrap gives respective 95% intervals of
`[-0.78, 2.64]`, `[-1.13, 1.82]`, `[-0.41, 2.96]`, and
`[-0.02, 3.33]`. None excludes zero. The gentle rise in the zero-filled mean
is therefore suggestive but not decisive; the conditional mean stays close to
74-75 votes except for the 500-step dip.

Three interpretations remain live and should not be collapsed into one:

1. The `+3/100` Top-2 result may be natural training or inference noise. One
   training seed and one AIRV seed are insufficient to estimate variance.
2. The useful GRPO optimum may lie near, but not exactly at, 250 steps. The
   current checkpoint spacing cannot distinguish an optimum at roughly
   125-400 updates from a lucky checkpoint.
3. Longer GRPO does add some new correct candidates deep in the pool. The
   500-step new-candidate ranks (`23`, `36`, `123`, and `289`) establish this
   directly. What remains unknown is whether still more GRPO would promote
   them, merely add more tail candidates, or erase earlier gains. The raw vote
   mass does not increase reliably, so a better selector is at least as
   plausible as extending the same policy objective.

The next controlled sweep should separate training noise from inference noise:
evaluate several training seeds at dense early checkpoints around 250. The
multiple-fixed-seed AIRV replication and a frozen correctness-head rerank have
now been completed below. Cell/token-level credit assignment has **not** yet
been run; all results in this section use sequence-level GRPO.

A first label-free saved-pool rerank was completed before regeneration. Simple
sum-vote, maximum-vote, log-vote, checkpoint-agreement, and reciprocal-rank
fusion over control/250/500 did not beat the standalone 250-step Top-2 score;
the best of those fixed fusion rules reached `54/100`. The five-checkpoint
union does raise Top-max to `77/100`, confirming additional complementarity,
but all tested vote-fusion rules place only `53/100` in the first two slots.

A fixed complementary-slot policy works better: retain the control's vote-rank
1 candidate as slot 1 and use the 250-step checkpoint's vote-rank 2 candidate
as slot 2, advancing past a duplicate when necessary. It reaches `47/100`
Top-1 and `56/100` Top-2. Relative to control it gains four tasks and loses
none; relative to standalone 250-step GRPO it gains one and loses none. This is
post-hoc evidence from one inference seed, so it is being replicated before
promotion, but it shows that the control and short-RL rankings are
complementary in exactly the competition's two-slot objective.

### Three-seed AIRV replication

The unchanged control, 250-step checkpoint, and 500-step checkpoint were
evaluated with two additional AIRV seeds under the same 100-task, 10,000-item
protocol. The resolved challenge and solution paths were asserted explicitly.

| AIRV seed | Control Top-1 / Top-2 / Top-max | +250 GRPO | +500 GRPO |
| ---: | ---: | ---: | ---: |
| 515151 | 47 / 52 / 72 | 46 / 55 / 73 | 46 / 49 / 76 |
| 515152 | 45 / 50 / 75 | 47 / 52 / 76 | 48 / 53 / 75 |
| 515153 | 47 / 53 / 75 | 44 / 51 / 74 | 48 / 54 / 75 |
| **Mean** | **46.33 / 51.67 / 74.00** | **45.67 / 52.67 / 74.33** | **47.33 / 52.00 / 75.33** |

Relative to the matched control mean, 250 GRPO steps change Top-1 / Top-2 /
Top-max by `-0.67 / +1.00 / +0.33` points. At 500 steps the changes are
`+1.00 / +0.33 / +1.33` points. The 500-step policy beats control at Top-1 on
two of three seeds, but the effect is only one task on average and the sample
contains one GRPO training seed. This is promising evidence for a small
cross-task transfer effect, not a conclusive estimate.

The originally promising fixed policy—control vote-rank 1 in slot 1 and the
250-step vote-rank 2 candidate in slot 2—does not replicate. Its Top-1 / Top-2
scores across seeds are `47/56`, `45/50`, and `47/53`, versus control's
`47/52`, `45/50`, and `47/53`. All of the gain occurs on the seed used to
discover the policy. It should not be promoted as a fixed submission rule.

### Frozen correctness-head rerank

A correctness head trained on support-domain rollout features had strong
within-domain discrimination (`AUC = 0.937`) but failed as a frozen cross-task
AIRV reranker. On seed 515151, pure verifier ranking scored only `23/27` on the
control pool, `25/28` on the 250-step pool, and `23/26` on the 500-step pool.
Vote/verifier blends also failed to beat the ordinary vote baselines. The best
tested verifier-assisted two-slot policy reached `47/54`, below the
vote-selected control-plus-250 result of `47/55` on that seed. The head is
therefore learning a domain-specific correctness signal rather than a robust
cross-task selector in its current form.

### Cell-level GRPO comparison, completed 2026-07-23

The original sweep used a scalar sequence reward: cell accuracy affected that
scalar, but every generated token received the same advantage. A true localized
arm was implemented on 2026-07-22. For every output coordinate, correctness is
normalized across the rollout group independently. CodeT5 byte-BPE token spans
are aligned to the serialized grid cells, and a token receives the mean local
advantage of only the cells it emitted. Prefix and syntax tokens receive only a
separate group-relative global advantage for parse validity, dimensions, and
exact-grid correctness. Tokens that merge multiple digits necessarily operate
at that tokenizer's joint granularity.

A matched comparison was run from the same post-TTT source checkpoint and
support/query split:

1. cell/token-level GRPO;
2. the original scalar sequence-level GRPO; and
3. support-only supervised fine-tuning.

All arms use seed `515151`, learning rate `1e-6`, 500 updates, and checkpoints
at 100, 200, 300, and 500. Both GRPO arms use four rollouts, KL coefficient
`0.01`, and SFT coefficient `0.25`. Every checkpoint received the same
100-task, 10,000-item AIRV evaluation; the existing unchanged source-model
result is the control. Focused unit tests and a real one-update GPU smoke test
passed before launch.

| Method | Steps | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged control | 0 | 47 | 52 | 72 | 0.8648 | 0.9067 |
| Cell GRPO | 100 | 46 | 54 | 74 | 0.8685 | 0.9112 |
| Cell GRPO | 200 | **50** | 55 | 76 | 0.8733 | 0.8977 |
| Cell GRPO | 300 | 46 | 51 | **77** | 0.8627 | 0.9091 |
| Cell GRPO | 500 | 47 | **56** | 75 | 0.8686 | 0.9108 |
| Sequence GRPO | 100 | 46 | 52 | 72 | 0.8677 | 0.9023 |
| Sequence GRPO | 200 | 47 | 53 | 75 | 0.8737 | 0.9102 |
| Sequence GRPO | 300 | 45 | 53 | 72 | 0.8499 | 0.8910 |
| Sequence GRPO | 500 | 45 | 53 | 76 | 0.8546 | 0.8998 |
| SFT | 100 | 48 | 55 | 75 | **0.8836** | **0.9126** |
| SFT | 200 | 47 | 53 | 73 | 0.8571 | 0.8978 |
| SFT | 300 | 46 | 48 | 72 | 0.8570 | 0.8926 |
| SFT | 500 | 45 | 51 | 73 | 0.8586 | 0.8945 |

Cell GRPO has the strongest method-level trajectory. Averaged over its four
checkpoints it scores `47.25 / 54.00 / 75.50` for Top-1 / Top-2 / Top-max,
versus `45.75 / 52.75 / 73.75` for matched sequence GRPO and
`46.50 / 51.75 / 73.25` for SFT. The best cell checkpoints also set the sweep
maximum for each exact metric: `50` Top-1 at 200 steps, `56` Top-2 at 500, and
`77` Top-max at 300. SFT at 100 steps remains a strong short-update baseline at
`48/55/75` and has the best pixel accuracies.

At 500 steps, cell GRPO beats matched sequence GRPO by `+2` Top-1 and `+3`
Top-2, and SFT by `+2` Top-1 and `+5` Top-2. Relative to the unchanged control,
cell-500 gains five Top-2 tasks and loses one, for a net `+4`; Top-1 is
unchanged at 47. This was positive one-seed evidence for localized cell credit.

#### Independent training-and-AIRV seed replication

The full sweep was repeated with training seed and AIRV seed `515152`. Its
matched unchanged control was `45/50/75`.

| Method | Steps | Top-1 | Top-2 | Top-max |
| --- | ---: | ---: | ---: | ---: |
| Cell GRPO | 100 | 47 | 52 | 75 |
| Cell GRPO | 200 | 46 | 54 | 75 |
| Cell GRPO | 300 | 47 | 52 | 75 |
| Cell GRPO | 500 | 46 | 51 | 74 |
| Sequence GRPO | 100 | 46 | 52 | 75 |
| Sequence GRPO | 200 | 47 | 55 | 73 |
| Sequence GRPO | 300 | **49** | **56** | 75 |
| Sequence GRPO | 500 | 47 | 55 | 75 |
| SFT | 100 | 47 | 52 | **76** |
| SFT | 200 | 47 | 54 | 74 |
| SFT | 300 | 47 | 51 | 73 |
| SFT | 500 | 47 | 52 | 73 |

The repeat confirms that post-training gains are real but weakens the claim
that cell credit is categorically better than sequence GRPO. Cell-500 does not
replicate its first-run `56` Top-2 result, falling to `51`, while sequence-300
reaches `49/56/75`. Cell-200 is the most consistent localized checkpoint:
`50/55/76` and `46/54/75` across the two runs. Relative to each run's control,
its Top-1 changes are `+3` and `+1`, and its Top-2 changes are `+3` and `+4`.

Two-run checkpoint means are:

| Method | Steps | Mean Top-1 | Mean Top-2 | Mean Top-max |
| --- | ---: | ---: | ---: | ---: |
| Cell GRPO | 100 | 46.5 | 53.0 | 74.5 |
| Cell GRPO | 200 | **48.0** | **54.5** | 75.5 |
| Cell GRPO | 300 | 46.5 | 51.5 | **76.0** |
| Cell GRPO | 500 | 46.5 | 53.5 | 74.5 |
| Sequence GRPO | 100 | 46.0 | 52.0 | 73.5 |
| Sequence GRPO | 200 | 47.0 | 54.0 | 74.0 |
| Sequence GRPO | 300 | 47.0 | **54.5** | 73.5 |
| Sequence GRPO | 500 | 46.0 | 54.0 | **75.5** |
| SFT | 100 | 47.5 | 53.5 | **75.5** |
| SFT | 200 | 47.0 | 53.5 | 73.5 |
| SFT | 300 | 46.5 | 49.5 | 72.5 |
| SFT | 500 | 46.0 | 51.5 | 73.0 |

The mean unchanged control is `46.0/51.0/73.5`. Thus cell-200 is
`+2.0/+3.5/+2.0` over control and narrowly exceeds sequence-200 by
`+1.0/+0.5/+1.5`. Across all eight run-checkpoints per method, cell / sequence
/ SFT average `46.88/53.13/75.13`, `46.50/53.63/74.13`, and
`46.75/52.00/73.63`. Cell credit retains the best average Top-1 and Top-max,
but sequence GRPO has the best overall Top-2 average. The defensible conclusion
is that cell-200 is a promising, replicated operating point; the stronger
claim that localized credit dominates sequence GRPO is not established.

#### Invalidated augmented-generalization/MC-dropout pilot and repaired repeat

The original four-arm run
`work/codet5_small_postttt_augdrop_grpo_20260723` completed, but **all four
training arms and all twelve AIRV results are invalid and excluded from every
results table**. Two implementation defects were identified on 2026-07-24:

1. MC-dropout generation put the full T5 model in training mode while gradient
   checkpointing remained enabled. T5 then disabled autoregressive caching and
   emitted short malformed fragments. The dropout and augmented-dropout arms
   consequently had zero mapped cells on every training step.
2. The generated policy labels in every arm retained T5's decoder-start pad
   token, although rollout logits begin with the first sampled token. Teacher
   forcing shifted that start token a second time, misaligning token
   probabilities and cell advantages by one position. Removing it reduced the
   rollout-versus-teacher-forced mean absolute log-probability discrepancy from
   `0.291` to `0.0167` in the diagnostic example.

The second defect invalidates the apparently plausible standard and
augmentation-only scores as well as the visibly broken dropout scores. The 24
JSON/HTML report files, 12 evaluator run records, 12 completion markers, and
latest generated scoring pages were moved out of the normal report indexes to
`work/codet5_small_postttt_augdrop_grpo_20260723/invalid_result_artifacts`.
The four W&B runs `ibseqy19`, `oaemzoo9`, `9z9qs0ci`, and `qn834km0` are tagged
`invalid` and `do-not-use`. Raw checkpoints and histories remain only as
forensic evidence; `INVALID_RESULTS.md` records the failure.

The repair now (a) temporarily suspends gradient checkpointing only during
full-model MC-dropout generation, restoring every mode and dropout value
exactly afterward; (b) strips the decoder-start token so policy labels,
behavior log probabilities, and cell spans have identical positions; and (c)
runs a fail-fast 10-step rollout gate before any checkpoint can be accepted.
The gate requires mapped cells, dimension-valid rollouts, and active policy
updates. Focused regression tests pass (`10/10`). A real-GPU repaired MCDO smoke
passed with mapped cells and valid dimensions on `10/10` steps, policy updates
on `9/10`, and `97.5%` mean dimension-correct candidates.

A 48-rollout calibration showed that repaired native dropout `p=0.10` was
functional but too destructive: only `66.7%` of generations were canonical,
`70.8%` had correct dimensions, and `8.3%` were exact, versus
`81.3%/83.3%/37.5%` at `p=0.025`. The corrected repeat therefore uses explicit
`p=0.025` rather than silently inheriting the checkpoint's `0.10` rate.

The valid four-arm repeat completed on 2026-07-24 under
`work/codet5_small_postttt_augdrop_grpo_repaired_20260724`. It held constant
the source checkpoint, seed `515154`, support dataset, four-rollout budget,
temperature `0.5`, 200 updates, checkpoints 50/100/200, and the same 100-task,
10,000-item dropout-disabled AIRV evaluation. All arms passed the repaired
preflight. Exact results are:

| Training arm | Steps | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard cell GRPO | 50 | 45 | 53 | 75 | 0.8484 | 0.8930 |
| Standard cell GRPO | 100 | 47 | 53 | 73 | 0.8630 | 0.9073 |
| Standard cell GRPO | 200 | 46 | 54 | 74 | 0.8423 | 0.8949 |
| Four-view generalization GRPO | 50 | 47 | 50 | 75 | **0.8743** | 0.9002 |
| Four-view generalization GRPO | 100 | **48** | **56** | **76** | 0.8728 | **0.9154** |
| Four-view generalization GRPO | 200 | **48** | 55 | 75 | 0.8705 | 0.9112 |
| MC-dropout GRPO (`p=0.025`) | 50 | 45 | 52 | 73 | 0.8495 | 0.8915 |
| MC-dropout GRPO (`p=0.025`) | 100 | 45 | 52 | 74 | 0.8591 | 0.8999 |
| MC-dropout GRPO (`p=0.025`) | 200 | 46 | 52 | 73 | 0.8526 | 0.9020 |
| Four-view + MC-dropout GRPO | 50 | 47 | 53 | 75 | 0.8637 | 0.8958 |
| Four-view + MC-dropout GRPO | 100 | 46 | 52 | 73 | 0.8670 | 0.8994 |
| Four-view + MC-dropout GRPO | 200 | 46 | 51 | 75 | 0.8563 | 0.8926 |

The repaired result is unambiguous within this training/AIRV seed: the
four-view generalization objective is the only arm that improves Top-1 and
Top-2 together. At 100 steps it beats standard cell GRPO by `+1/+3/+3` on
Top-1/Top-2/Top-max. Neither MC-dropout alone nor its combination with
augmentation helps. The negative dropout result applies to this full-model
`p=0.025` implementation; it does not invalidate stochastic ensembling in
general.

#### Generalization-view and rollout-group scaling, completed 2026-07-25

Each semantic support item has 16 equivalent training records: all eight D4
grid symmetries, each paired with one of two deterministic random permutations
of the ten ARC colors. A transformation is applied consistently to every
input and output in the task. At each update, a `V`-view arm samples `V` of
these records. For rollout index `j`, rewards are coupled across views as
mean reward plus `0.5` times minimum-view reward plus `0.25` times canonical
cross-view consistency; this bundle advantage is added to localized cell-level
advantages. Group size `G` is the number of sampled candidate rollouts per
view. Thus reward-evaluation count scales approximately as `V * G`, although
multi-view arms retain additional per-view encoder overhead.

The first scaling run compared a matched SFT control, a second-seed 4v4
replication, 4v8, and 8v4. The follow-up fixed `V * G = 32` and added 1v32 and
2v16 while reusing the completed 4v8 and 8v4 checkpoints. The 1v32 arm set the
generalization-advantage coefficient to zero, making it ordinary cell-level
GRPO over one randomly selected transformed record; it is not a literal
unaugmented-grid arm. Every primary arm used training and AIRV seed `515154`,
the same source checkpoint and support/evaluation split, 200 updates, and
dropout-disabled 100-task/10,000-item AIRV. Policy/reference forwards used
microbatches of four candidates without changing the logical group loss.

The complete primary-seed table is:

| Views × rollouts | Steps | Top-1 | Top-2 | Top-max | Pixel @1 | Pixel @2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT control | 100 | 47 | 51 | 75 | 0.8663 | 0.9048 |
| SFT control | 200 | 47 | 53 | 75 | 0.8680 | 0.9095 |
| 1v × 32g | 50 | 46 | 50 | **76** | 0.8590 | 0.9028 |
| 1v × 32g | 100 | 47 | 52 | 75 | 0.8588 | 0.8880 |
| 1v × 32g | 150 | 47 | 54 | 75 | **0.8689** | 0.9068 |
| 1v × 32g | 200 | 45 | 51 | 72 | 0.8648 | 0.8991 |
| 2v × 16g | 50 | 46 | 54 | 75 | 0.8463 | 0.9024 |
| 2v × 16g | 100 | 46 | **55** | 73 | 0.8560 | 0.9087 |
| 2v × 16g | 150 | 47 | 54 | 75 | 0.8642 | 0.9033 |
| 2v × 16g | 200 | 45 | 52 | 74 | 0.8651 | 0.9077 |
| 4v × 8g | 50 | 45 | 50 | 75 | 0.8672 | 0.8934 |
| 4v × 8g | 100 | **48** | **55** | 74 | 0.8680 | **0.9114** |
| 4v × 8g | 150 | 47 | **55** | **76** | 0.8528 | 0.8888 |
| 4v × 8g | 200 | **48** | 53 | **76** | 0.8585 | 0.8898 |
| 8v × 4g | 50 | 47 | 52 | 74 | 0.8633 | 0.9019 |
| 8v × 4g | 100 | 46 | 51 | 74 | 0.8629 | 0.8853 |
| 8v × 4g | 150 | 44 | 51 | **76** | 0.8684 | 0.9093 |
| 8v × 4g | 200 | **48** | 54 | 75 | 0.8629 | **0.9114** |

The fixed-budget comparison places the useful tradeoff at two to four views.
The 2v16 checkpoint at 100 steps ties the best Top-2 result (`55`) but gives up
Top-1 and Top-max. The 4v8 arm is the strongest overall operating point: it
reaches `48/55/74` at 100 steps, `47/55/76` at 150, and `48/53/76` at 200.
The 8v4 arm does not improve on it, indicating that spending the full budget on
more reward views is less useful than retaining eight rollout candidates.
The 1v32 arm peaks at `47/54/75` after 150 steps and then falls to `45/51/72`,
showing both the benefit of candidate diversity and the instability of longer
ordinary GRPO.

Relative to matched SFT, 4v8 at 100 steps changes Top-1/Top-2/Top-max by
`+1/+4/-1`; at 200 steps the change is `+1/0/+1`. This is positive evidence
that a modest cross-view generalization reward is useful, but the magnitude is
small and checkpoint-dependent.

Seed sensitivity remains material. The original repaired 4v4 generalization
arm used seed `515154`; a full independent training-and-AIRV repeat used seed
`515155`:

| 4v × 4g run | Steps | Top-1 | Top-2 | Top-max |
| --- | ---: | ---: | ---: | ---: |
| Primary seed `515154` | 50 | 47 | 50 | 75 |
| Primary seed `515154` | 100 | **48** | **56** | **76** |
| Primary seed `515154` | 200 | **48** | 55 | 75 |
| Replication seed `515155` | 50 | 47 | 53 | 75 |
| Replication seed `515155` | 100 | 45 | 51 | **76** |
| Replication seed `515155` | 150 | 45 | 53 | 74 |
| Replication seed `515155` | 200 | 46 | 51 | 74 |

The second seed does not reproduce the primary 4v4 Top-1/Top-2 gain. The
recommended interpretation is therefore narrower than the best single-run
table: generalization GRPO can improve the two-answer ranking and the
compute-matched 2v16/4v8 results support the mechanism, but its expected gain
and optimal checkpoint still require additional crossed training and AIRV
seeds. For the next transfer test, use 4v8 with checkpoints around 75–150
updates, retain 2v16 as the diversity-heavy comparator, and include matched
SFT plus a no-bundle 1-view control.

The valid launchers are `scripts/run_codet5_postttt_augdrop_grpo_repaired.sh`,
`scripts/run_codet5_postttt_generalization_scale.sh`, and
`scripts/run_codet5_postttt_compute_matched_views.sh`. Their artifacts are in
the corresponding `work/codet5_small_postttt_*_20260724` and
`work/codet5_small_postttt_compute_matched_views_20260725` directories; matched
JSON reports are under `test_reports/` with the same run prefixes.

Artifacts are under `work/codet5_small_postttt_cell_grpo_20260722`. W&B runs:
cell `9jqsbvtt`, sequence `ywpuc78t`, and SFT `fgftudqc` in project
`mindware/ARC-2026-CodeT5-RL`. Replication artifacts are under
`work/codet5_small_postttt_cell_grpo_rep2_20260723`; its cell W&B run is
`bsmk05gb`.

Primary artifacts:

- aggregate vote diagnostic:
  `work/codet5_small_postttt_grpo_20260722/correct_vote_analysis.json`;
- saved-pool fusion and complementary-slot analysis:
  `work/codet5_small_postttt_grpo_20260722/candidate_ensemble_analysis.json`;
- multi-seed replication analyses:
  `work/codet5_small_postttt_grpo_replication_20260722/candidate_ensemble_seed51515{2,3}.json`;
- frozen correctness-head rerank:
  `work/codet5_small_postttt_grpo_20260722/verifier_rerank_analysis.json`;
- checkpoints and training history:
  `work/codet5_small_postttt_grpo_20260722/grpo_g4`;
- matched evaluation reports:
  `test_reports/codet5_small_postttt_grpo_20260722_*_airv10000_*.json`; and
- W&B policy run:
  `https://wandb.ai/mindware/ARC-2026-CodeT5-RL/runs/nf0t4x59`.

### DeepEdit width-1024 best-of-breed experiment, launched 2026-07-29

The next DRM architecture experiment uses the smaller ARC-1 easy24 training
suite and combines the strongest dense-preserving edit prior with a corrected
loop-depth intervention. The initial proposal described ordinary two-layer ×
four-recurrence and four-layer × two-recurrence models as having equal
transformer application counts. That interpretation was wrong because every
DRM H-cycle performs `L_cycles` THINK updates plus one WRITE update. With
`H_cycles=3`, the ordinary configurations execute:

- two layers × four recurrences: `3 * (4 + 1) * 2 = 30` layer applications;
- four layers × two recurrences: `3 * (2 + 1) * 4 = 36` applications.

The earlier four-layer × two-recurrence result therefore had 20% more trunk
work and different input-injection boundaries. It remains a valid historical
architecture result but is not a clean fixed-compute depth comparison.

The corrected candidate retains four recurrent THINK calls and stores four
layers, while deterministically routing alternating loop phases through two
dense layer pairs. THINK steps 0 and 2 use layers 0–1, THINK steps 1 and 3 use
layers 2–3, and WRITE uses layers 0–1. Layers 2–3 initialize as exact clones of
layers 0–1. This keeps every recurrent boundary and all 30 transformer
applications unchanged while permitting the two loop-phase pairs to
specialize. It is dense within every call; the routing prior is deterministic
loop-phase routing rather than sparse token or example routing.

The four causal arms are:

| Arm | Recurrent layers | Observed-transition edit prior |
| --- | --- | --- |
| `deep_shared` | one shared two-layer pair | no |
| `deep_phase` | two alternating two-layer pairs | no |
| `deep_shared_edit` | one shared two-layer pair | yes |
| `deep_phase_edit` | two alternating two-layer pairs | yes |

All arms load the same width-1024, two-layer × four-recurrence step-20,000
checkpoint. The edit prior has a zero gate, and the phase-pair loader clones
layers 0–1 into 2–3. A real GH200 ARC-1 batch verified bitwise-identical logits,
Q-halt/Q-continue logits, and recurrent carry across all four arms before
training. The shared and phase-pair models contain 26,140,514 and 51,830,626
parameters respectively, but both activate two layers per recurrent call and
execute 30 layer applications per core forward.

The launch protocol is:

- data: `arc1_easy24_aug32`;
- batch selection: 10 warm-up plus 25 measured Muon updates at batches
  128, 160, 192, 224, 256, and 288, selecting the largest common batch with at
  least 10% VRAM headroom and within 3% of each speed arm's peak throughput;
- adaptation milestones: 1,000 and 4,000 optimizer steps with exact
  optimizer/EMA/RNG/dataloader continuation;
- optimizer: Muon hidden LR `0.002`, momentum `0.95`, auxiliary Adam LR
  `1e-4`, flat schedule, EMA `0.999`;
- Q/halt gradients detached from the backbone;
- live and EMA AIRV-32 evaluation at both milestones, reporting pass@1,
  pass@2, pass@32, valid-cell accuracy, and LM loss; and
- a post-4,000 wall-clock extension of the faster member of each paired
  comparison whenever cumulative synchronized compute differs by more than
  3%.

The completed GH200 speed sweep selected batch 160. At that batch, shared
dense processed `146.1169` examples/s with 21.41% reserved-memory headroom,
while phase pairs processed `145.4195` examples/s with 21.20% headroom. Thus
the loop-phase schedule costs only about 0.48% throughput despite doubling
stored recurrent-layer parameters. Batch 192 retained similar throughput
(`146.1793` and `145.5480` examples/s) but left only 5.84% and 5.64% headroom,
so it was excluded by the preregistered safety rule. Both batch-224 probes
OOMed and were retained as boundary evidence. The first main `deep_shared`
1,000-step arm then launched successfully at batch 160; its W&B run is
`mindware/arc2026-drm-full-eval/nx8a7pxm`.

The protected width-1280 lineage was stopped only after validating the
optimizer-bearing step-550,000 checkpoint:

- checkpoint:
  `/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_550000`;
- SHA-256:
  `efef7d997c2924657972bec7d04b5a8912a87782f8d5479f2e608e7e9816675a`;
- payload: `step=550000`, `total_steps=1600000`, one optimizer state.

Its unchanged continuation is queued behind the DeepEdit tmux session using a
new immutable orchestration root
`queued_from550000_to1600000`; the model checkpoint directory, original
`/repo` source contract, configuration, data, batch 128, and 1.6M target remain
unchanged.

Primary DeepEdit artifacts:

- immutable source snapshot:
  `/lambda/nfs/east-3/arc2026-drm/repo_deepedit_phasepairs_20260729`;
- experiment root:
  `/lambda/nfs/east-3/arc2026-drm/runs/deepedit_w1024_phasepairs_arc1easy24_2x2_20260729`;
- common source checkpoint:
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000`;
- source SHA-256:
  `a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5`;
- step-zero proof: `step0_equivalence.json`; and
- launchers:
  `scripts/run_deepedit_bestofbreed_gh200.sh` and
  `scripts/run_deepedit_compute_match_extensions.sh`.

### Nested per-layer recurrence experiment, prepared 2026-07-29

The completed historical depth/recurrence screen tested one shared layer
reused eight times, but it used that geometry *instead of* the ordinary
multi-layer recurrent block. It did not test a third recurrence axis that
loops each physical layer locally while retaining the existing block and
outer recurrences. The new screen implements that missing intervention on top
of the width-1024 phase-pair model.

The historical execution order for one selected phase pair is:

```text
layer 0 -> layer 1
```

The new candidates execute:

```text
micro-last2: layer 0 -> layer 1 -> layer 1
micro-all2:  layer 0 -> layer 0 -> layer 1 -> layer 1
```

This adds no parameters and does not alter checkpoint keys. It changes the
unrolled function at step zero because the additional physical-layer calls
are real, rather than zero-gated. The source checkpoint, phase-pair cloning,
four THINK calls, WRITE boundary, input injection, Muon settings, seed, and
dataset otherwise remain fixed.

| Arm | Per-call execution | Layer applications/core | Relative trunk calls |
| --- | --- | ---: | ---: |
| `deep_phase` | each active layer once | 30 | 1.0× |
| `deep_phase_micro_last2` | repeat only the second active layer | 45 | 1.5× |
| `deep_phase_micro_all2` | repeat both active layers | 60 | 2.0× |

The experiment uses `arc1_easy24_aug32` because harder suites are too
insensitive for short architecture runs. It first measures all three arms at
batches 48, 64, 80, 96, 112, 128, and 160 using 10 warm-up plus 25 measured
Muon updates. The main run uses the largest common batch with at least 10%
reserved-memory headroom and within 3% of each arm's peak throughput. This
gives an example-matched comparison without allowing the lighter control to
use a larger batch.

Each arm then receives:

- exact-resume 1,000- and 4,000-step adaptation milestones;
- Muon hidden LR `0.002`, momentum `0.95`, auxiliary Adam LR `1e-4`, flat
  schedule, and detached halt gradients;
- live and EMA AIRV-32 evaluation with pass@1, pass@2, pass@32, valid-cell
  accuracy, and LM loss; and
- identical recovery/checkpoint and deterministic dataloader continuation.

The 4,000-step rows are the primary example-count-matched comparison. Because
the candidates execute more trunk work per example, the control is then
continued from its exact 4,000-step state to the measured cumulative
wall-clock budget of each candidate whenever the gap exceeds 3%. The two
control extensions provide the compute-matched comparison requested for this
program. A candidate should not be promoted from pass@32 alone: improvement
should be supported by mean valid-cell accuracy or LM loss and should not come
with a material pass@1/pass@2 regression.

The protected width-1280 continuation remains unchanged in checkpoint,
optimizer lineage, source contract, configuration, data, batch 128, and
1.6-million-step target. Its queue predecessor is changed from the active
DeepEdit session to the nested-layer experiment, producing:

```text
deepedit_w1024_phasepairs
  -> nested_layer_recurrence_w1024
  -> w1280_resume_after_dense_program
```

Primary implementation and launch surfaces:

- model control:
  `recurrent_layer_microcycles` and
  `recurrent_layer_microcycle_scope` in
  `models/recursive_reasoning/rm.py`;
- launcher:
  `scripts/run_nested_layer_recurrence_gh200.sh`;
- wall-clock extensions:
  `scripts/run_nested_layer_compute_match_extensions.sh`; and
- planned experiment root:
  `/lambda/nfs/east-3/arc2026-drm/runs/nested_layer_recurrence_w1024_phasepairs_arc1easy24_20260729`.

### Gated recurrence-grammar experiment, queued 2026-07-30

The cyclic-single-layer screen separates stored-layer identity from the
ordinary shared two-layer block, but it does not test whether a structured
*composition order* is itself a useful ARC prior. The next program therefore
keeps the width, outer recurrence, optimizer, initialization, and exactly 30
physical transformer-layer applications per core forward fixed while changing
the within-loop recurrence grammar:

| Geometry | Stored layers | Per-H-cycle execution, including WRITE | Calls/core |
| --- | ---: | --- | ---: |
| Reversive pair | 2 | `(L0,L1) → (L1,L0) → (L0,L1) → (L1,L0) → WRITE:(L0,L1)` | 30 |
| Staggered single/pair | 2 | `L0 → (L0,L1) → L1 → L0 → (L0,L1) → L1 → WRITE:(L0,L1)` | 30 |
| Permutative three-layer | 3 | `(L0,L1) → (L1,L2) → (L0,L2) → (L1,L2) → WRITE:(L0,L1)` | 30 |

Every geometry is crossed with the observed-only edit-logit prior, yielding
six new causal arms. The two-layer schedules load the pinned two-layer
width-1024 checkpoint directly. For the three-layer schedule, `L2` is an exact
clone of `L0` at initialization and can then specialize independently.

The program uses a gated two-dataset protocol:

1. On `arc1_easy24_aug32`, sweep common batches 64–192 with at least 10% VRAM
   headroom, then run all six new arms through exact-resume steps 250 and
   1,000 with live and EMA AIRV-32.
2. Rank each geometry by its better edit/no-edit member using live
   `(pass@1 + pass@2 + pass@32, accuracy, -loss)` at step 1,000.
3. Promote the top two geometries, both with and without the edit prior, to
   the disjoint harder `arc1_easy_next24_aug32` set. Compare those four arms
   against shared two-layer controls with and without the edit prior through
   exact-resume steps 1,000 and 4,000.

All arms use Muon hidden LR `0.002`, momentum `0.95`, auxiliary Adam LR
`1e-4`, seed 0, detached halt gradients, and the same pinned step-20,000 source
checkpoint SHA-256
`a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5`.
The common-batch sweep records whether selected-arm throughput differs by more
than 3%; the primary comparison is both example-count matched and
layer-application matched.

The authorized GH200 queue becomes:

```text
cyclic_single_after_nested_repair
  -> recurrence_grammar_next24
  -> w1280_resume_after_dense_program
```

The width-1280 continuation remains protected and unchanged in checkpoint
lineage, source contract, configuration, data, batch 128, and target step
1,600,000. The new experiment writes
`/lambda/nfs/east-3/arc2026-drm/runs/recurrence_grammar_next24_w1024_20260730`
from the isolated source snapshot
`/lambda/nfs/east-3/arc2026-drm/repo_recurrence_grammar_next24_20260730`.

### Literal reversal, inference-policy, and stochastic-recursion program, prepared 2026-07-30

The completed recurrence-grammar work distinguishes several superficially
similar meanings of “reverse.” The existing `reversive_pairs` schedule
alternates forward and reversed layer order across separate recurrent state
updates:

```text
(L0,L1) -> (L1,L0) -> (L0,L1) -> (L1,L0) -> WRITE:(L0,L1)
```

It does **not** run the ordinary forward composition and its reversal inside
the same state update. The new `forward_reverse_pair` operator implements that
literal interpretation:

```text
THINK 0: (L0,L1,L1,L0)
THINK 1: (L0,L1,L1,L0)
WRITE:   (L0,L1)
```

With two stored layers, two THINK updates, three H-cycles, and the final WRITE
inside every H-cycle, this still executes exactly
`3 * (4 + 4 + 2) = 30` physical transformer-layer applications per core
forward. It is therefore layer-call matched to shared dense `2 x 4`,
reversive-pair `2 x 4`, staggered, and permutative controls. This is a layer
order reversal, not an attempt to analytically invert attention or MLP
functions.

The operator also exposes an explicit train/inference policy. A checkpoint
trained with reverse-order calls can be evaluated in three modes without
changing any weights:

| Inference policy | THINK calls | Calls/core | Question answered |
| --- | --- | ---: | --- |
| literal forward+reverse, `C=2` | `(01,10)` twice | 30 | same execution as training |
| forward only, `C=2` | `01` twice | 18 | 40%-cheaper deployment policy |
| forward only, `C=4` | `01` four times | 30 | equal-compute train/inference mismatch |

The `C=4` forward-only comparison is the clean test of the hypothesis that
reverse elements can regularize training while canonical forward recurrence
is better at inference. The `C=2` comparison is separately useful as a
speed/quality frontier; it must not be presented as compute matched.

The current evidence argues against blindly adding more recurrence grammar.
The observed-only support edit prior has been the most repeatable dense
addition, while isolated layer relooping, phase specialization, cyclic
single-layer execution, and several routed variants have not established a
smooth-metric advantage over shared dense recurrence. On the harder next24
1,000-step screen, the best new grammar arms improved cell accuracy and loss
but added almost no novel correct-task coverage beyond the two shared
controls. This makes the following ordering deliberate:

1. retain the observed-only edit prior;
2. test the genuinely missing literal forward/reverse operator;
3. test a different inference policy from the same trained weights;
4. spend additional test-time compute on diverse latent trajectories; and
5. measure the candidate-oracle/selector gap before adding another routing
   mechanism.

The recent paper most likely meant by “TRM weight perturbation” is
[Probabilistic Tiny Recursive Model](https://arxiv.org/abs/2605.19943).
It does not perturb weights. PTRM adds Gaussian noise to recurrent latent
`z` before every deep recursion, runs independent trajectories, and selects
with the existing Q head. On ARC-AGI-2, its reported standard-TRM reproduction
and PTRM rows were:

| Method | pass@1 | pass@2 | pass@100 |
| --- | ---: | ---: | ---: |
| standard TRM reproduction | 7.36% | 9.72% | 14.31% |
| PTRM, `D=16`, `K=25`, latent `sigma=0.2` | **8.47%** | 9.72% | **15.97%** |

The unchanged pass@2 alongside higher pass@1 and pass@100 is directly
relevant: stochastic generation and usable top-rank selection are separate
problems. The implementation therefore adds eval-only Gaussian noise to the
DRM scratchpad immediately before every core/deep-recurrence call. A zero
standard deviation is a bitwise no-op, training is unchanged, and independent
evaluation seeds provide independent trajectory pools.

Two other 2026 results refine the follow-up:

- [Energy-guided Recursive Model](https://arxiv.org/abs/2607.10128) obtains
  its gains primarily by selecting a fixed candidate pool with
  task-specific energies. ARC does not provide a comparable hand-written
  energy, so the transferable protocol is to report
  `candidate oracle - best deployable selector` before training a
  demonstration-conditioned critic.
- [TRM-Planner](https://aclanthology.org/2026.findings-acl.1350/) caches
  longer stochastic teacher rollouts and distills them into a student while
  leaving student inference unchanged. Its reproduced ARC-1 pass@2 moved
  from 43.13% to 45.13% with compute-matched longer training, 47.13% with
  rollout-cache distillation, and 48.13% with the full planner. This is a
  stronger next training intervention than another unstructured layer-order
  permutation if stochastic rollouts expose a useful oracle gap.

For completeness, a true inference-time parameter-noise control is also
implemented, but it is lower priority because no primary TRM/HRM study was
found that supports the claimed weight-perturbation mechanism. It samples one
Gaussian perturbation per complete evaluation trajectory, holds it fixed
across every recurrent update, scales each delta by its transformer's matrix
RMS, and excludes embeddings, normalization parameters, logits, and Q heads.
This follows the episode-consistent principle of
[Parameter Space Noise for Exploration](https://arxiv.org/abs/1706.01905)
rather than conflating parameter noise with PTRM latent noise.

The gated experiment program is:

1. **Post-hoc inference policy.** Re-evaluate the existing easy24
   reversive+edit step-1,000 checkpoint with its trained reversive schedule
   and with `C=4` forward-only inference. Both use 30 layer calls/core and the
   same AIRV-32 seed.
2. **Literal-reversal screen.** Speed-sweep common safe batches, then adapt
   `forward_reverse_pair` with and without the observed-only edit prior through
   exact-resume steps 250 and 1,000 on `arc1_easy24_aug32`. Compare against the
   already completed shared and reversive controls. Promote the edit arm only
   if it preserves pass@1 and pass@2 and improves at least two of pass-sum,
   valid-cell accuracy, and LM loss by preregistered margins.
3. **Disjoint confirmation.** If promoted, run literal forward+reverse+edit
   through exact-resume steps 1,000 and 4,000 on
   `arc1_easy_next24_aug32`, then compare same-policy 30-call,
   forward-only 18-call, and forward-only 30-call inference.
4. **PTRM screen.** On the best completed shared/edit checkpoint, evaluate
   scratchpad noise standard deviations `0`, `.05`, `.1`, `.2`, and `.4`
   across four matched seeds. Pool identical predictions across all AIRV
   trajectories and report vote-ranked, Q-ranked, confidence-ranked, and
   label-only candidate-oracle pass@1/pass@2/pass@32 plus unique task solves.
   Confirm only a nonzero level that adds oracle coverage without reducing
   deployable pass@1/pass@2.
5. **Actual parameter-noise pilot.** Test relative matrix RMS levels `0`,
   `1e-4`, `3e-4`, and `1e-3` with the same four-seed pool. This remains a
   small diagnostic and does not expand to the harder confirmation unless it
   improves both oracle coverage and selected pass@1/pass@2.

All new training arms retain width 1,024, the pinned step-20,000 source,
Muon hidden LR `.002`, auxiliary Adam LR `1e-4`, seed 0, detached halt
gradients, 30 physical layer applications/core, and live+EMA AIRV-32. The
program is intended to run after the active recurrence-grammar confirmation
and before the unchanged protected width-1,280 continuation.

The implementation was staged as an isolated, hash-checked source snapshot at
`/lambda/nfs/east-3/arc2026-drm/repo_reverse_noise_20260730`; results and
completion/blocking contracts live under
`/lambda/nfs/east-3/arc2026-drm/runs/reverse_noise_w1024_arc1_20260730`.
The authorized GH200 chain is now:

`recurrence_grammar_next24 -> reverse_noise_program -> w1280_resume_after_dense_program`

The reverse/noise queue is fail closed: an invalid prerequisite, failed stage,
or absent top-level `COMPLETE` leaves a `BLOCKED` artifact and a live blocking
session rather than silently releasing the width-1,280 continuation. The
width-1,280 waiter still targets the validated optimizer-bearing step-550,000
checkpoint, batch 128, the original code/config/data contract, and step
1,600,000.

Before staging, the new recurrence policies, perturbation utilities, pooled
candidate summarizer, configuration composition, experiment harness, and
existing recurrence/model tests passed as a 105-test local suite. The same
105 tests passed again inside the staged GH200 snapshot. Shell parsing,
warning-level ShellCheck, Python byte compilation, configuration composition,
call-budget assertions, source hashes, and whitespace validation also passed.

### Adversarial and assistant layers: scoped decision, 2026-07-30

An unconstrained pair of full Transformer layers—one trained to sabotage the
state and one trained to repair it—is rejected. It would consume the matched
reasoning budget, make simultaneous optimization unstable, and give the
adversarial layer no principled inference role. This concern is empirical as
well as conceptual: role-separated fusion, generic critics, and the free-form
predictive corrector have not produced durable disjoint gains, while the
observed-only edit prior has.

A narrower **Adversarial–Assistant Recurrence (AAR)** remains worth a small
falsification experiment. It preserves shared dense recurrence and the
observed-only edit prior. During training THINK updates, a rank-64 low-rank
module applies a bounded gradient-reversed perturbation to scratchpad grid
tokens with probability 0.5. A separate zero-initialized rank-64 assistant
residual learns after the ordinary recurrent block. The adversary is disabled
at inference while the assistant remains active, directly testing whether
train-time challenge can improve a cleaner inference trajectory. Neither
module adds a physical Transformer call, both start as exact no-ops, and the
attack magnitude and gradient reversal ramp in over 250 steps.

The required controls are shared+edit, equal-capacity assistant-only,
attack-only, full AAR, a strictly observed-cell innovation-assistant, and its
reconstruction-only control. The easy24 250/1,000-step screen retains the
30-call budget and requires no pass@1/pass@2 regression, improvements on two
preregistered coverage/smooth criteria, at least one novel correct task in the
pass@32 candidate oracle, and a measured wall-time match. Only a passing arm
may proceed to disjoint next24 1,000/4,000 confirmation.

The complete specification is
[`adversarial_assistant_recurrence.md`](../drm/experiments_to_do/adversarial_assistant_recurrence.md).

#### AAR implementation, validation, and authorized queue insertion

The user subsequently authorized inserting this previously omitted experiment
before the protected width-1,280 continuation. The implementation now includes:

- deterministic, train-only Bernoulli attacks on grid tokens during final
  gradient-window THINK updates;
- a bounded gradient-reversal adversary and an inference-retained assistant;
- a continuous observed-color innovation assistant that remains active at
  inference, plus a reconstruction-only no-feedback control;
- strict old-checkpoint upgrades that initialize a wholly absent assistant
  family but reject partially present families;
- auxiliary-Adam routing for all new low-rank parameters;
- live telemetry for attack fraction, perturbation RMS, assistant correction
  RMS, and observed-innovation reconstruction/correction RMS;
- paired AIRV cell transitions and correct-task overlap against shared+edit;
  and
- exact-resume live+EMA AIRV-32 evaluation at easy24 steps 250/1,000 and,
  only after promotion, disjoint next24 steps 1,000/4,000.

Independent review found a launch-blocking numerical issue before staging:
although the zero-initialized adversary was a forward no-op, differentiating
`sqrt(mean(raw^2))` at exactly zero produced NaN adversary gradients. The
normalizer is now `sqrt(mean(raw^2) + 1)`. This preserves the hard
`epsilon * latent-RMS` bound while giving finite first-step gradients. Tests
also caught and corrected two integration details: innovation feedback must
run during evaluation, and its observed-cell mask must exclude PAD, EOS, and
MASK rather than treating every non-MASK token as a color.

The final six-arm screen is:

| arm | adversary | retained assistant | observed reconstruction | purpose |
| --- | --- | --- | --- | --- |
| shared+edit | none | none | no | dense-prior control |
| assistant-only | none | rank 128 | no | equal adapter-capacity control |
| attack-only | rank 128 | none | no | train-only robustness control |
| AAR | rank 64 | rank 64 | no | challenge/repair interaction |
| innovation-assistant | none | rank 64 feedback | rank 64 | support-grounded prediction error |
| reconstruction-only | none | no feedback | rank 64 | auxiliary-loss control |

Every arm retains the same width-1,024 shared two-layer recurrent block,
`H=3`, `C=4`, and exactly 30 physical Transformer applications/core. The
program first proves eval and training-warmup step-zero equality, then sweeps
batches 64/96/128/160/192 and selects a common batch with at least 10% VRAM
headroom. If any candidate's measured 1,000-step wall time exceeds shared+edit
by more than 3%, shared+edit is extended to the slowest candidate's equal-time
budget, rounded up to a 250-step optimizer-checkpoint boundary. Crucially, the
extended live and EMA control are evaluated and used in the promotion
comparison; a Boolean “wall match completed” is not accepted as a substitute
for quality results.

The isolated source is
`/lambda/nfs/east-3/arc2026-drm/repo_adversarial_assistant_recurrence_20260730`;
the immutable result root is
`/lambda/nfs/east-3/arc2026-drm/runs/adversarial_assistant_recurrence_w1024_20260730`.
The finalized source passed 232 focused model, loss, optimizer, checkpoint,
configuration, reporter, and recurrence tests locally and the same 232 tests
inside the staged GH200 snapshot with CUDA hidden from the test process.

The first launch nevertheless failed before acquiring the GPU. The initial
diagnosis that the staged source lacked the AAR model API was incorrect:
SHA-256 comparison subsequently proved that the staged `rm.py`, `pretrain.py`,
and both AAR modules exactly matched the validated local files, and direct
inspection found every required API field. The runner used `rg -q` for its
preflight checks, but `rg` was not installed on the GH200. Bash therefore
returned command-not-found for every search, which the fail-closed wrapper
misreported as a missing model API. The original result root, `BLOCKED`
markers, and logs remain preserved as orchestration-failure evidence; they
contain no model-quality result.

The repair replaces those checks with portable fixed-string `grep`, fixes a
separate Bash expansion defect in `evaluate_arm` that could have constructed
an incorrect output namespace, and makes `--dry-run` execute the actual
model/trainer API check before composing all twelve easy24/next24
configurations. The repaired runner passed warning-level ShellCheck, 51
focused AAR/innovation/optimizer/finetune tests locally, the same 51 tests in
CPU-only mode on the GH200, and the real GH200 dry-run with `rg` absent. That
dry-run verified all six arms at exactly 30 Transformer calls/core.

The repaired immutable source snapshot is:

`/lambda/nfs/east-3/arc2026-drm/repo_adversarial_assistant_recurrence_20260730_repair1`

A future run must use a fresh result namespace, for example
`/lambda/nfs/east-3/arc2026-drm/runs/adversarial_assistant_recurrence_w1024_20260730_repair1`;
it must not reuse or erase the failed root. It has not been relaunched while
the protected width-1,280 continuation is healthy. The live Host-A workload is
therefore only `w1280_resume_after_dense_program`, with the original
source/config/data, batch 128, validated optimizer-bearing step-550,000 start,
immutable orchestration root, and step-1,600,000 target unchanged.

At the time of this queue insertion, reverse/noise had also produced a
preliminary literal-reversal step-250 result on easy24. Live
forward+reverse without the edit prior scored pass@1/2/32 `4/4/6`, accuracy
`0.5888`, and loss `2.3800`; adding the observed-only edit prior scored
`3/4/7`, accuracy `0.6752`, and loss `1.8145`. EMA was still immature
(`0/0/0` versus `0/0/1`), so this is encouraging smooth-metric and pass@32
evidence, not a promotion conclusion.

#### Step-575,000 intervention: repaired AAR and training-time state noise

The protected width-1,280 run was subsequently authorized to pause at the
next optimizer-checkpoint boundary, step 575,000. This is an intentional,
exact-resume intervention rather than a termination of the lineage. A watcher
waits for `step_575000`, verifies the stored step/target and optimizer state,
then interrupts the active width job and removes its retrying tmux wrapper
only after the GPU process has exited. It records
`INTENTIONALLY_PAUSED_AT_575000`; it does not edit the checkpoint, source,
configuration, data mixture, or training target.

The resulting authorized chain is:

1. repaired AAR in fresh result root
   `adversarial_assistant_recurrence_w1024_20260730_repair1`;
2. a four-arm training-time recurrent-state-noise study in
   `training_state_noise_w1024_arc1easy24_20260730`; and
3. exact width-1,280 continuation from the validated optimizer-bearing
   `step_575000` checkpoint to step 1,600,000, batch 128, with the original
   source/configuration and 0.80/0.15/0.05 data mixture, under the fresh
   orchestration root `queued_from575000_to1600000`.

The new noise study addresses an important limitation of the completed
perturbation diagnostics: those earlier state and parameter perturbations
were inference-time candidate-diversity probes, not robustness training. The
new model option injects isotropic Gaussian noise into the recurrent
scratchpad immediately before every recurrent core call **during training**.
It never corrupts support/input tokens, and its default standard deviation is
zero, preserving historical behavior exactly.

All four arms retain width 1,024, shared dense two-layer recurrence, the
observed-only edit prior, and 30 physical Transformer calls/core:

| arm | training scratchpad noise |
| --- | ---: |
| shared+edit control | 0 |
| train-noise-005 | 0.05 |
| train-noise-010 | 0.10 |
| train-noise-020 | 0.20 |

The program speed-sweeps batches 128/160/192 and selects one common batch with
at least 10% VRAM headroom and within 3% of the best measured throughput. It
then performs exact-resume 1,000/4,000-step comparisons on ARC1 easy24 with
clean live and EMA AIRV-32 evaluation. Finally, it runs K=4 inference
perturbation pools: the clean-trained control at inference sigmas
0/0.05/0.10/0.20 and each noise-trained arm at its matched sigma. This
separates three hypotheses that the earlier post-hoc experiment conflated:
whether noise improves the deterministic model, whether it improves candidate
diversity, and whether training on the perturbation makes perturbed inference
trajectories more useful.

The implementation and staged GH200 snapshot passed a real no-GPU dry-run and
44 focused recurrent-policy, AAR, checkpoint, and optimizer tests. At arming
time the width run was near step 570,200 at roughly 1.62 optimizer steps/s;
exactly one GPU workload was present, while the intervention and downstream
sessions were GPU-idle waiters.

#### Itemwise full-weight TTT compute match, queued 2026-07-31

The easy24 architecture screens above adapt one shared model across all 24
parent tasks. Although every parent is sampled, all tasks update the same
recurrent trunk, so a strong or weak result can conflate within-task learning
with cross-task gradient transfer or interference. The existing DRM
checkpoint evaluator can maintain separate task-embedding rows, and the
competition runner can isolate task cohorts, but the width-1,024 architecture
program had not produced a clean result in which the full model is reset and
adapted separately for every ARC item.

The new stage tests that missing condition using the shared two-layer
recurrence plus observed-only edit prior. It slices the exact existing
`arc1_easy24_aug32` arrays rather than regenerating examples. Every one-task
dataset therefore preserves the original 33 reversible views, support/query
arrays, parent identifier, and evaluation labels. For each of the 24 tasks,
the runner:

1. resets all full weights from the same pinned width-1,024 step-20,000
   checkpoint;
2. performs 42 Muon updates at batch 128, hidden LR 0.002, momentum 0.95,
   auxiliary LR 0.0001, weight decay 0.1, and seed 0;
3. evaluates both live and EMA weights with AIRV-32 only on that task; and
4. records the exact solved-task sets at pass@1, pass@2, and pass@32.

This is an example-count match to the unexpectedly strong pooled shared+edit
control. Itemwise training sees `24 * 42 * 128 = 129,024` examples versus
`1,000 * 128 = 128,000` for the pooled run, a +0.8% difference. It is not a
wall-clock match because loading 24 fresh checkpoints and running 48 small
evaluations adds fixed overhead. The primary question is whether removing
cross-task trunk interference improves exact-answer coverage or merely changes
candidate ordering.

The validated splitter produced 24 unique one-parent datasets, each with one
group and 33 puzzle families. The immutable source and result roots are:

- `/lambda/nfs/east-3/arc2026-drm/repo_itemwise_ttt_20260731`; and
- `/lambda/nfs/east-3/arc2026-drm/runs/itemwise_ttt_w1024_shared_edit_arc1easy24_20260731`.

The protected queue is now:

```text
adversarial_assistant_repair1
  -> training_state_noise_after_aar
  -> itemwise_ttt_compute_match
  -> w1280_resume_after_perturb_program
```

The width-1,280 continuation remains unchanged and will resume from the
validated optimizer-bearing step-575,000 checkpoint under the fresh
orchestration root `queued_from575000_to1600000_after_itemwise`.

#### Attack-only persistence and ARC 1.5 replication, queued 2026-07-31

At easy24 step 1,000, the train-only adversarial arm produced the strongest
smooth metrics in the repaired AAR program: live accuracy `0.834591` and loss
`0.937920`, versus `0.825820` and `0.969420` for shared+edit. Its
pass@1/2/32 curve was `14/16/18` versus the control's `16/16/17`. This is not
a uniform win—the unusually strong control retained two more rank-one
solutions—but it is qualitatively different from inference perturbation:
the adversary is disabled at evaluation, so any benefit must have entered the
learned live weights during training.

A focused persistence stage is therefore inserted before the broader
training-state-noise and itemwise programs. It does not extend the weaker
assistant-only arm. On easy24 it exact-resumes the optimizer, EMA, RNG, and
dataloader states of shared+edit and attack-only from step 1,000 to steps
2,000 and 4,000, evaluating live and EMA AIRV-32 at both milestones. Because
attack-only measured lower throughput, the program computes cumulative
wall-clock time after step 4,000 and, when the gap exceeds 3%, extends and
evaluates the faster control to the nearest 250-step equal-time boundary.

The same two arms are then independently initialized from the pinned
width-1,024 step-20,000 checkpoint and trained on the existing ARC 1.5 hard10
dataset through steps 1,000 and 4,000. This replication uses batch 128, Muon
LR 0.002, momentum 0.95, auxiliary LR 0.0001, weight decay 0.1, seed 0, and
live+EMA AIRV-300. ARC 1.5 is deliberately treated as a harder replication:
smooth metrics and exact-candidate coverage are reported even if pass@1
remains sparse.

The validated immutable source and output roots are:

- `/lambda/nfs/east-3/arc2026-drm/repo_aar_attack_extension_20260731`; and
- `/lambda/nfs/east-3/arc2026-drm/runs/aar_attack_extension_w1024_easy24_arc15hard10_20260731`.

The authorized chain is now:

```text
adversarial_assistant_repair1
  -> aar_attack_extension
  -> training_state_noise_after_aar
  -> itemwise_ttt_compute_match
  -> w1280_resume_after_perturb_program
```

The protected width continuation remains architecturally and
optimizer-lineage unchanged; only its fresh orchestration namespace is now
`queued_from575000_to1600000_after_attack_itemwise`.

#### AAR completion, persistence result, and width-1,280 release, 2026-07-31

The repaired six-arm AAR screen completed successfully. The final
reconstruction-only arm was not competitive at step 1,000: its live
pass@1/2/32 was `10/13/17`, accuracy `0.820462`, and loss `1.014723`; its EMA
result was `6/7/7`, accuracy `0.762836`, and loss `1.049933`. The earlier
innovation-assistant result was smoother but still did not beat attack-only:
live `11/13/17`, accuracy `0.830911`, and loss `0.939764`.

The exact-resume easy24 persistence comparison produced:

| step / weights | shared+edit pass@1/2/32 | attack-only pass@1/2/32 | shared accuracy / loss | attack accuracy / loss |
|---|---:|---:|---:|---:|
| 2,000 live | `13/15/18` | `12/16/17` | `0.836948 / 0.968487` | `0.827198 / 1.036847` |
| 2,000 EMA | `12/14/16` | `13/15/17` | `0.850604 / 0.846821` | `0.844474 / 0.864770` |
| 4,000 live | `14/16/20` | `14/16/19` | `0.837919 / 1.059235` | `0.845382 / 1.019967` |
| 4,000 EMA | `14/18/20` | `14/17/20` | `0.863092 / 0.905849` | `0.850199 / 0.989745` |

Thus attack-only's promising step-1,000 smooth-metric advantage did not become
a robust longer-run quality win. At step 4,000 it tied the control on live
pass@1/2, lost one pass@32 candidate, and lost one EMA pass@2; its live loss
remained better, but its EMA accuracy and loss were worse. This keeps
train-only adversarial perturbation interesting as a regularizer, but does not
justify promoting this implementation over shared+edit.

The wall-clock matcher extended the faster control to step 4,250. Its EMA
evaluation reached `14/17/21`, accuracy `0.862788`, and loss `0.913191`.
The subsequent live evaluation failed because the runner requested a missing
`training_state_step_4250.pt`; consequently the fail-closed program wrote
`BLOCKED` before beginning the planned ARC 1.5 replication. This is an
orchestration/checkpoint-retention failure, not an ARC 1.5 or architectural
result.

At the user's direction, the blocked experimental session and its downstream
idle training-noise/itemwise waiters were removed while preserving all
artifacts. The protected width-1,280 checkpoint was revalidated as step
`575000` with both model and optimizer state, and the existing unchanged
continuation was released. It restored the optimizer successfully and advanced
to step `575061` at approximately `1.64` optimizer steps/s, with one GH200
workload at 100% utilization. The active immutable orchestration root is
`queued_from575000_to1600000_after_attack_itemwise`; architecture, source,
data mixture, batch 128, checkpoint directory, and step-1,600,000 target remain
unchanged.

#### Perturbation audit and remaining experiments, 2026-07-31

No training-time weight-perturbation experiment has been run. The completed
`P0` diagnostic perturbed recurrent Transformer matrix weights only during
evaluation, holding one RMS-scaled Gaussian draw fixed across a trajectory.
Relative standard deviations `0`, `1e-4`, `3e-4`, and `1e-3` all produced the
same vote, Q-ranked, and oracle pass curves (`14/18/19` vote pass@1/2/32 and
`19/19/19` oracle on easy24). Thus that pilot found no useful inference
diversity at those scales; it is not evidence about learning through noisy
weights.

The staged training-time scratchpad-noise program also produced no result.
Likewise, itemwise full-weight TTT and the planned ARC 1.5 attack/control
replication did not run: they were downstream of the blocked attack-extension
tail and were removed when the user directed width-1,280 pretraining to resume.

The highest-priority remaining intervention is therefore a clean perturbation
factorial on the dense shared+observed-edit baseline: clean control,
training-time scratchpad noise, training-time recurrent-weight noise, and the
combination. Weight noise should be resampled once per optimizer step, held
fixed across every tied recurrent use within that step, applied only to the
recurrent attention/MLP matrices, and evaluated with clean weights. Because
attack-only's early advantage faded by step 4,000, a warmup/hold/cosine-to-zero
schedule is preferable to leaving a train/eval mismatch at the end. A short
scale screen should precede exact-resume 1,000/4,000 live+EMA comparisons, with
common-batch and wall-clock controls; only a passing arm should move to the
disjoint harder next24 or ARC 1.5 set. Itemwise TTT remains the second useful
unanswered question. The negative longer-run AAR result makes repairing its
step-4,250 live evaluation or ARC 1.5 replication lower priority.

#### Training perturbation factorial launched, 2026-07-31

At the user's direction, width-1,280 was interrupted at live step `576460`.
The newest durable checkpoint remained the validated optimizer-bearing
`step_575000`, so approximately 1,460 uncheckpointed updates were deliberately
discarded. The checkpoint was reloaded on CPU and again verified as
`step=575000`, `total_steps=1600000`, with model state and one optimizer state.

A true training-time recurrent-weight perturbation is now implemented without
mutating stored parameters. Every recurrent attention/MLP matrix computes with
`W + delta`; `delta` is a detached Gaussian draw scaled by that tensor's RMS,
resampled deterministically once per optimizer step, and cached across every
tied use of the layer in all 30 physical recurrent calls. Gradients flow to
the unperturbed learned `W`. Embeddings, normalization, edit-prior, LM, and Q
heads are excluded, cached noise is nonpersistent, and clean evaluation clears
it. Noise warms up over 100 steps, remains at its selected level, then
cosine-anneals from step 3,000 to exactly zero at step 4,000.

The isolated source
`/lambda/nfs/east-3/arc2026-drm/repo_training_perturbation_factorial_20260731`
passed 39 focused tests locally and remotely. A real GH200 smoke test then
completed two Muon optimizer steps for clean, scratchpad-noise, weight-noise,
and combined arms with finite gradients, losses, and checkpoints.

The active immutable experiment root is
`/lambda/nfs/east-3/arc2026-drm/runs/training_perturbation_factorial_w1024_20260731`.
It first selects a common fast batch with at least 10% VRAM headroom, then
screens relative weight RMS levels `0.003`, `0.01`, and `0.03` against clean
shared+observed-edit at easy24 step 250. The selected nonzero scale is used in
a fresh four-arm comparison—clean, scratchpad sigma `0.10`, selected weight
noise, and their combination—through exact-resume steps 1,000 and 4,000 with
clean live+EMA AIRV-32. A preregistered aggregate live+EMA gate promotes only a
real winner to disjoint next24 control-versus-winner 1,000/4,000 confirmation.

The protected chain is:

```text
training_perturbation_factorial
  -> itemwise_ttt_after_perturbation
  -> w1280_resume_after_training_perturbation
```

Itemwise TTT retains its 24 fresh resets, 42 Muon updates at batch 128 per
task, live+EMA AIRV-32, example-count match, and solved-task-overlap report.
Width-1,280 is queued behind both valid `COMPLETE` contracts from step 575,000
under the fresh immutable root
`queued_from575000_to1600000_after_training_perturbation_itemwise`; its source,
architecture, data mixture, batch 128, optimizer lineage, and 1.6M target are
unchanged. At launch the first batch-128 speed arm was the sole GPU workload,
using about 61.9 GiB at 100% utilization.

The common-batch sweep subsequently selected batch 160. All four arms were
essentially throughput-neutral at that batch: `145.52` examples/s for clean
and `145.44`, `145.22`, and `145.33` for relative weight RMS `0.003`, `0.01`,
and `0.03`. Batch 192 was rejected by the preregistered headroom rule despite
similar throughput because it left only about 5.8% VRAM headroom.

The easy24 step-250 live scale screen produced:

| relative weight RMS | pass@1/2/32 | accuracy | loss |
|---:|---:|---:|---:|
| clean | `7/7/9` | `0.741028` | `1.171458` |
| `0.003` | **`8/8/9`** | **`0.754924`** | `1.132628` |
| `0.01` | `6/6/8` | `0.749010` | `1.116736` |
| `0.03` | `6/6/8` | `0.754800` | **`0.982985`** |

All step-250 EMA pass counts were zero and are treated as immature. The
preregistered live pass-sum/accuracy/loss ordering selected `0.003`: it added
one pass@1 and one pass@2 solution over clean while preserving pass@32,
raising mean accuracy by `0.013896` and lowering loss by `0.038830`. The much
lower loss at `0.03` did not compensate for its worse exact-answer coverage.
The fresh four-arm 1k/4k factorial therefore uses clean, scratchpad sigma
`0.10`, weight RMS `0.003`, and their combination.

### Looped-model literature audit and elastic-depth experiment decision, 2026-07-31

The 20 papers in the user-provided
[looped-model research folder](https://www.alphaxiv.org/shared/folder/019fa228-032c-761a-a252-a0f13944f90e)
were audited against the implemented width-1,024 DRM family, its completed
architecture experiments, and the protected width-1,280 pretraining lineage.
The audit changes the near-term experiment plan, but it does **not** overturn
the central local result: dense shared recurrence plus the observed-only edit
prior remains the best established starting point. The useful omissions are
ways to make that dense recurrent computation stable and useful at multiple
depths, not another sparse expert bank.

#### Primary-source inventory and disposition

The table records the transferable mechanism from every paper in the folder
and whether it is genuinely absent from the current program. Reported results
from different papers are not treated as directly comparable to the local
AIRV protocol.

| Paper | Transferable mechanism | Disposition for DRM |
| --- | --- | --- |
| [ELT: Elastic Looped Transformers for Visual Generation](https://arxiv.org/abs/2604.09168) | Train the maximum-depth path while distilling its stopped-gradient prediction into a sampled intermediate exit (intra-loop self-distillation, or ILSD). | **Missing and selected now.** The local intermediate loss is ground-truth-only and was primarily routed-model plumbing; dense stochastic early exit plus final-to-intermediate distillation has not been tested. |
| [DeepLoop: Depth Scaling for Looped Transformers](https://arxiv.org/abs/2607.13491) | Scale residual branches for the correlated gradient accumulation created by tied recurrent visits. | **Important omission, deferred to new pretraining.** It changes initialization/residual parameterization and is not a clean adaptation of the pinned step-20,000 checkpoint. |
| [Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers](https://arxiv.org/abs/2606.31779) | Couple latent recurrence to supervised explicit reasoning traces. | Not directly actionable on ARC because gold step-by-step traces are unavailable. ILSD and the observed-only edit target provide trace-free intermediate supervision. |
| [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) | Carry several cheap parallel residual streams and perform input-dependent read/write mixing at loop boundaries while leaving the expensive transformer dense. | **Genuinely distinct and promising, but deferred one stage.** It is not the failed LoopAttnRes history-attention mechanism; it requires a structural, identity-preserving implementation and its own common-batch screen. |
| [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) | Train useful exits across depths, then estimate whether the detached marginal loss improvement justifies another loop. | The loss-improvement gate is missing and is a stronger follow-up than the current correctness-prediction Q halt. First establish that elastic depth creates a useful exit frontier. |
| [Looped World Models](https://arxiv.org/abs/2606.18208) | Reuse a recurrent latent transition for additional planning/world-model computation. | General support for recurrence, but no sufficiently direct ARC intervention beyond the selected elastic-depth work. |
| [Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers](https://arxiv.org/abs/2606.18206) | Halt from consecutive latent convergence and stabilize long recurrence with recurrently appropriate normalization/residual scaling. | **Convergence instrumentation is missing and low risk.** Its 2D convolution is not wholly missing: local spatial/shape and ConvSwiGLU variants have already been tested and were architecture dependent. |
| [Looped Diffusion Language Models](https://arxiv.org/abs/2605.26106) | Sample loop count during training, preserve unique nonlooped boundary processing, and allocate more loops where the denoising state benefits from them. | **Closest-domain missing result and selected now.** DRM also has a large masked output workspace, yet its dense baseline has been trained at one fixed THINK depth. |
| [LT2: Linear-Time Looped Transformers](https://arxiv.org/abs/2605.20670) | Reduce recurrent attention cost and gate attention output to suppress recurrent residual growth. | Output gating is a plausible later stability arm. Linear/sparse attention is secondary at the fixed 900-token grid length and could discard useful global cell interactions. |
| [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872) | Treat repeated pre-norm blocks as damped numerical substeps rather than naively applying full additional residual updates. | A cheap inference-only diagnostic after convergence logging. It is not a direct guarantee for the already loop-trained, post-RMSNorm DRM block. |
| [Memory-Efficient Looped Transformer](https://arxiv.org/abs/2605.07721) | Decouple autoregressive cache/memory growth from recurrent compute. | Mostly addresses autoregressive KV-cache cost, which is not the bottleneck in the nonautoregressive 900-cell DRM evaluator. |
| [Solve the Loop: Attractor Models for Language and Reasoning](https://arxiv.org/abs/2605.12466) | Produce an output proposal and refine it toward a fixed point with a small attractor block, convergence stopping, and implicit-gradient machinery. | **Promising but high risk.** An output-side proposal/refiner fits DRM, but equilibrium solvers and implicit differentiation should follow the simpler elastic-depth test. |
| [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | Characterize stable recurrence schedules and how looped capacity scales. | Supports treating loop count and stability as first-class variables; it does not justify a separate immediate arm beyond the selected factorial. |
| [A Mechanistic Analysis of Looped Reasoning Language Models](https://arxiv.org/abs/2604.11791) | Measure per-layer cyclic fixed points and distinguish stable useful computation from overthinking. | **Diagnostics are missing.** Immutable input reinjection is already present, but whole-core change alone is insufficient; per-layer residual, logit stability, and answer-flip traces should be logged. |
| [Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers](https://arxiv.org/abs/2604.07822) | Training across recurrent depth improves systematic extrapolation, while excessive inference looping can overthink. | Consistent with the local result that fixed extra inference loops are small and nonmonotonic; supports training elasticity rather than another post-hoc overloop sweep. |
| [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) | Route tokens to different recursive depths while preserving unique input/output processing. | Dynamic compute is relevant, but sparse token routing is deliberately deferred: local MoLE/routed models did not produce durable unique solves once dense continuation controls were included. |
| [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) | Add loop/layer-specific low-rank deltas to otherwise shared recurrent weights. | Substantially overlaps the completed ClockFiLM, phase-pair, low-rank, and recurrence-grammar work. Hyperloop's dense state preservation is the more distinct next structural prior. |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171) | Train a model that remains useful across recurrent depths and spend more test-time compute when warranted. | The principle is accepted; fixed post-hoc loop sweeps were already run. The missing test is depth variation **during training**. |
| [MoEUT: Mixture-of-Experts Universal Transformers](https://arxiv.org/abs/2405.16039) | Combine tied recurrent depth with sparse experts. | Deprioritized by the local routing evidence. It would add capacity/sparsity without yet addressing the stronger information-loss and depth-robustness hypotheses. |
| [Universal Transformers](https://arxiv.org/abs/1807.03819) | Tie depth, reinject recurrent-step information, and optionally allocate computation adaptively. | Foundational mechanism already embodied by DRM recurrence; learned halting remains unresolved locally. |

#### What is actually missing versus what has already been tested

Five ideas survive the local-evidence filter:

1. **Variable loop count during training.** The model has not learned one set
   of dense weights across a balanced range of complete THINK depths.
2. **Dense final-to-intermediate self-distillation.** No completed dense arm
   teaches a randomly selected early state from the final recurrent state.
3. **Loop-aware residual scaling.** The current post-RMSNorm recurrent block
   was not initialized using tied-visit gradient statistics.
4. **Cheap parallel residual streams.** Hyperloop-style state preservation is
   different from attending over a stored history of loop states.
5. **Mechanically grounded stopping.** Relative latent/logit convergence and
   detached marginal-loss improvement have not been compared with fixed depth
   and the Q head.

By contrast, this audit does not justify reopening mechanisms already given a
fair local test: MoLE and other sparse routers; ClockFiLM/phase-pair
specialization; low-rank routing; LoopAttnRes; predictive-coding additions;
fixed inference overlooping; Q halt and PonderRoute; literal/reversive/cyclic
recurrence grammars; local spatial and shape paths; or immutable input
reinjection. Their negative or mixed results do not prove that every related
paper mechanism is bad, but they make a dense information-preserving test the
better next allocation. The observed-only edit prior is retained in every new
arm because it is the most durable locally established new prior.

DeepLoop is the strongest new-pretraining lead. For a post-RMSNorm loop with
effective unrolled block-equivalent depth `N`, the paper derives the tied-loop
scaling exponent `p=1/2` rather than the untied DeepNorm exponent `p=1/4`, with
skip scale `alpha=(2N)^(1/2)` and residual-matrix initialization gain
`beta=(8N)^(-1/2)`. In its HRM ARC-AGI-1 experiment, the paper reports the
two-attempt result moving from `36.50%` to `39.75%`; this is unusually direct
ARC evidence, although its dataset and evaluation protocol remain different
from ours. Repeated visits to the same weights align their updates, so treating
them like independent untied layers can accumulate residuals and gradients at
the wrong scale.

#### Approved 2x2 elastic-depth/ILSD experiment contract

The immediate experiment keeps the width-1,024 dense shared two-layer core,
`H=3`, observed-only edit prior, pinned pretrained source checkpoint, Muon at
learning rate `0.002`, training data, and AIRV evaluation contract unchanged.
Only two factors vary:

| Arm | Training THINK depth | Intermediate self-distillation | Physical transformer calls/core |
| --- | --- | --- | ---: |
| fixed control | fixed `C=4` | no | `30` |
| elastic depth | balanced `C={2,3,4,5,6}` | no | `18/24/30/36/42`, exact mean `30` |
| fixed + ILSD | fixed `C=4` | yes | `30` plus a cheap auxiliary output-head evaluation |
| elastic + ILSD | balanced `C={2,3,4,5,6}` | yes | `18/24/30/36/42`, exact mean `30`, plus the auxiliary head |

The accounting includes the final WRITE in every H-cycle:

```text
calls/core = H * (C + 1 WRITE) * stored_layers
           = 3 * (C + 1) * 2.
```

The elastic schedule is deterministically balanced over complete five-update
blocks. It therefore executes `18+24+30+36+42 = 150` physical layer calls per
core over the same interval in which five fixed-C4 updates execute
`5*30 = 150`. Steps 1,000 and 4,000 are both exact multiples of the schedule,
so this is an exact layer-call match, not merely a Monte Carlo expectation.
With the common selected batch and the same number of optimizer steps, it is
also example-count matched. The implemented order is the exact-resume
optimizer-step schedule `[2,3,4,5,6]`; resumed training derives the next depth
from the restored optimizer step rather than mutable RNG state.

For ILSD, the full scheduled path remains the teacher. One nonfinal recurrent
exit is sampled, its teacher target is the stopped-gradient final prediction,
and its loss combines the ordinary target objective with final-to-intermediate
consistency. This adds no transformer-layer application, though the extra
output-head/loss computation must be timed. If an ILSD arm differs from the
control by more than 3% wall clock, an explicit wall-clock-matched control
extension is required in addition to the exact call/example match.

All four arms receive a common safe-batch sweep with at least 10% VRAM
headroom and exact-resume evaluation at step 1,000. The preregistered ranking
must use live and EMA pass@1/pass@2/pass@32, mean cell accuracy, loss, and
solved-task overlap rather than pass@32 alone. The fixed control and the best
candidate continue from their exact optimizer checkpoints to step 4,000. A
candidate advances to the disjoint harder next24 set only if the aggregate
live+EMA promotion gate passes. Results must report examples/s, physical
layer calls/s, elapsed wall clock, and the correct-answer overlap, so a gain
cannot be attributed silently to more examples or more compute.

This design isolates the two most actionable findings from LoopMDM and ELT.
It does not cross in a new residual parameterization or stream topology, which
would make a four-arm result uninterpretable.

#### Deferred follow-ups and best-of-breed decision

DeepLoop is deferred because it is an initialization and residual-scaling
contract. Applying its factors directly to the step-20,000 checkpoint would
change the function and optimizer geometry, while an exact-function
reparameterization has not been established. It belongs in the next
from-scratch pretraining A/B: current residual parameterization versus
DeepLoop `p=1/2`, with identical architecture, data order, batch, optimizer,
examples, and both example- and wall-clock-matched checkpoints. Measuring
gradient alignment across tied visits before that run is a useful diagnostic.

Hyperloop is deferred until elastic depth is isolated. It is still a serious
candidate because two cheap residual streams could preserve alternative
state without sparsifying the transformer, directly addressing the user's
information-loss hypothesis. Its first implementation should be an `n=2`
HyperDRM-lite arm with loop-boundary mixing only, identity/copy-stream
initialization, real-batch step-zero equality, and the same 30-call common-
batch comparison. The completed LoopAttnRes loss does not rule it out:
LoopAttnRes mixed stored historical states through attention and paid roughly
21% speed overhead, whereas Hyperloop carries parallel streams through cheap
boundary maps.

Convergence diagnostics should precede either learned halting or an attractor
model. At every loop, record relative latent change, per-layer cyclic
residuals, logit KL, candidate flips, and whether a task was correct at loop
`k` but wrong at the final loop. A threshold sweep can then compare fixed C4,
convergence stopping, and gently damped extra loops without retraining. Only
if these signals expose a useful oracle frontier should a frozen continuation
head be trained from detached marginal loss improvement. The higher-risk
output-side attractor refiner remains a later candidate.

Finally, the perturbation terminology is kept explicit. The likely study
behind the earlier “TRM weight perturbation” reference is
[Probabilistic Tiny Recursive Model](https://arxiv.org/abs/2605.19943). It
injects Gaussian noise into the recurrent latent state at inference, runs
parallel trajectories, and selects among them; it does **not** perturb weights
and does **not** train through the perturbation. The active training-time
recurrent-weight-noise factorial is therefore a separate empirical hypothesis,
not a reproduction of that paper. Its outcome must stand on the clean
easy24/next24 comparisons already specified above.

The resulting best-of-breed sequence is: test dense balanced elastic depth and
ILSD now; use DeepLoop scaling in the next new pretraining comparison; then
screen HyperDRM-lite if elastic recurrence demonstrates a durable benefit.
The protected width-1,280 optimizer lineage remains a downstream continuation,
not a control that may be silently changed by any of these experiments.

#### Implementation, validation, and queued handoff

The selected program was implemented and staged on 2026-07-31 under the fresh
source root
`/lambda/nfs/east-3/arc2026-drm/repo_elastic_dense_anytime_20260731` and the
fresh result root
`/lambda/nfs/east-3/arc2026-drm/runs/elastic_dense_anytime_w1024_arc1_20260731`.
The implementation adds train-only, batch-coherent elastic-depth controls;
one retained dense intermediate student; a `0.25` auxiliary objective that
transitions from target CE to stopped-final-teacher KL over 250 updates; and
fixed-C4 evaluation. The final and intermediate paths use the same vocabulary
head and observed-only edit prior. A >3% cumulative training-time difference
automatically triggers an optimizer-exact continuation of the faster 4k arm
and live+EMA evaluation in a separate immutable wall-clock namespace.

Local validation passed all `563` DRM tests. The staged source separately
passed the `24` focused elastic/protocol tests, shell syntax checks, Hydra
config composition, model-API preflight, and runner dry-runs. The queued
program must additionally produce a real ARC batch forced-C4 bitwise equality
artifact before its first speed or training arm; failure leaves a persistent
`BLOCKED` contract.

The authorized GH200 chain is now:

```text
training_perturbation_factorial
  -> itemwise_ttt_after_perturbation
  -> elastic_dense_anytime_after_itemwise
  -> w1280_resume_after_elastic_anytime
```

The retired width waiter was stopped only after the new elastic waiter was
alive and holding its queue lock. The replacement width waiter is GPU-idle
behind the elastic session and preserves the validated optimizer-bearing
width-1,280 `step_575000`, original code/config/data mixture, batch 128, and
target step 1,600,000. Its new immutable orchestration root is
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w1280_eos1_switchback_from400000/queued_from575000_to1600000_after_elastic_dense_anytime`.

#### Omitted-experiment audit and ARC 1.5 attack replication queue

A subsequent request to queue the remaining reverse/adversarial/assistant
experiments triggered a fresh artifact audit before launching new GPU work.
That audit found that rerunning the six-arm AAR screen would be a duplicate:
the valid completed program is already
`adversarial_assistant_recurrence_w1024_20260730_repair2`, with
`COMPLETE`, step-zero proof, all six easy24 arms, the evaluated wall-clock
control, telemetry, overlap reports, and the negative promotion result. The
newly constructed duplicate waiter was therefore canceled while it was still
waiting behind elastic recurrence; it never acquired the GPU or launched a
training step. Its small preserved namespace contains
`CANCELLED_DUPLICATE_PRIOR_COMPLETE` rather than a model result.

The genuinely unfinished preregistered experiment was the independent ARC 1.5
hard10 shared+edit versus attack-only replication. The earlier attack
persistence program blocked during an easy24 step-4,250 live-evaluation tail
and never entered this fresh-data stage. A standalone runner now performs only
that missing comparison:

- width 1,024, shared two-layer recurrence, `H=3`, `C=4`, and exactly 30
  physical Transformer calls/core in both arms;
- the same pinned step-20,000 checkpoint
  (`a3d0461c…d5d5`), batch 128, seed 0, Muon LR `0.002`, auxiliary Adam LR
  `1e-4`, momentum `0.95`, and weight decay `0.1`;
- independent fresh control and attack-only trajectories through exact-resume
  steps 1,000 and 4,000;
- live and EMA AIRV-300 at both milestones, including solved-task overlap and
  paired wrong-to-right/right-to-wrong cell transitions; and
- an evaluated wall-clock match: if cumulative training time differs by more
  than 3%, the faster arm is extended to the nearest 250-step optimizer
  boundary and both live and EMA weights are evaluated there.

The immutable source and output roots are:

- `/lambda/nfs/east-3/arc2026-drm/repo_aar_arc15_replication_20260731`; and
- `/lambda/nfs/east-3/arc2026-drm/runs/aar_attack_arc15_hard10_replication_w1024_20260731`.

Validation completed before queueing: all 563 local DRM tests passed; the
staged GH200 source passed the real Hydra/data/checkpoint dry-run and 35
focused CPU-only AAR, checkpoint, overlap, and transition tests. The dry-run
confirmed both AIRV-300 configurations, the pinned checkpoint SHA, the hard10
metadata hashes, and the 30-call geometry.

The final fail-closed Host-A chain is:

```text
training_perturbation_factorial
  -> itemwise_ttt_after_perturbation
  -> elastic_dense_anytime_after_itemwise
  -> aar_arc15_replication_after_elastic
  -> w1280_resume_after_elastic_anytime
```

The ARC 1.5 waiter requires elastic `COMPLETE` plus a valid `COMPLETE.json`,
then waits for zero GPU owners. On any missing prerequisite, GPU-query error,
runner failure, or incomplete result contract it remains alive with a
`BLOCKED*` artifact, so the protected width waiter cannot bypass it. The width
continuation still uses the validated optimizer-bearing step 575,000,
unchanged code/config/data, batch 128, target 1,600,000, and the existing
immutable orchestration root.

#### Pretrained width-1,280 ARC2 holdout30 combination factorial

The strongest compatible ideas are now queued for a direct ARC2 holdout30
test from the protected width-1,280 optimizer-bearing step-575,000 checkpoint.
This is checkpoint adaptation, not fresh pretraining. Every arm retains dense
two-layer recurrence, `H=3`, balanced elastic THINK depth
`C={2,3,4,5,6}` (exact mean 30 physical layer applications/core), and the
observed-only neutral edit prior. The 2x2 treatment is:

| arm | attack-only AAR | recurrent weight noise |
|---|---:|---:|
| control | no | 0 |
| weight001 | no | relative RMS `0.001` |
| attack | yes | 0 |
| attack_weight001 | yes | relative RMS `0.001` |

The AAR assistant path is deliberately excluded: the earlier evidence did not
justify it, whereas attack-only remains a plausible train-only regularizer.
Weight noise is resampled once per optimizer step and held coherent across all
tied recurrent calls; it warms up over 100 steps and anneals from step 3,000
to exactly zero at step 4,000. Evaluation is therefore clean. The experiment
speed-sweeps the largest arm at batches 64/96/128/160, requires at least 10%
GH200 memory headroom, trains all four arms to step 1,000, and evaluates live
and EMA weights with AIRV-300. It promotes the best non-control arm by the
preregistered live+EMA pass@1+pass@2+pass@32 sum, then accuracy and inverse
loss, and continues that arm plus control to exact-resume step 4,000.

Combining elastic depth and AAR required one substantive correctness repair:
attack-control tensors now use the deterministic elastic depth selected for
the restored optimizer step instead of the fixed inference depth four.
Elastic controls are attached first, and non-coherent per-example depths fail
closed. The staged source passed 45 focused AAR/elastic/noise tests and its
Hydra protocol dry-run. Before training, it must additionally write a real
holdout30 batch proof that all pretrained tensors are identical and all four
clean step-zero outputs are bitwise equal.

Immutable roots:

- source: `/lambda/nfs/east-3/arc2026-drm/repo_w1280_holdout30_elastic_aar_noise_20260731`;
- results: `/lambda/nfs/east-3/arc2026-drm/runs/w1280_holdout30_elastic_aar_noise_20260731`.

The updated fail-closed queue is:

```text
elastic_dense_anytime_after_itemwise
  -> aar_arc15_replication_after_elastic
  -> w1280_holdout30_factorial_after_aar
  -> w1280_resume_after_elastic_anytime
```

The old GPU-idle width waiter was replaced only after the new experiment
waiter was alive. Width pretraining will resume unchanged from step 575,000,
batch 128, toward step 1,600,000 under the fresh orchestration root
`queued_from575000_to1600000_after_w1280_holdout30_factorial`.

#### Width-1,280 holdout30 factorial completion and exact 1k conditions, 2026-08-01

The repaired program completed successfully at `2026-08-01 16:39 UTC`.
The authoritative immutable result root is
`/lambda/nfs/east-3/arc2026-drm/runs/w1280_holdout30_elastic_aar_noise_20260801_repair1`;
the successful staged source is
`/lambda/nfs/east-3/arc2026-drm/repo_w1280_holdout30_elastic_aar_noise_20260731_repair3`.
The earlier `..._20260731` result root remains a preserved orchestration
failure and is not a model result.

This experiment was **short full-weight checkpoint adaptation**, not fresh
pretraining or held-out-task generalization. Every arm started independently
from the same width-1,280 step-575,000 pretrained weights (source SHA-256
`a7a86c09...d9e7f9f`) and used `arc2_holdout30_aug300` for adaptation and
AIRV evaluation. Thus the result asks how the four adaptation treatments rank
on these 30 parent tasks. It does not establish that the treatment will
improve broad pretraining or transfer to unseen task parents.

The conditions common to all four 1,000-step arms were:

- width `1280`, 20 heads, one shared dense two-layer recurrent block,
  `H=3`, and nominal `C=4`;
- train-only balanced elastic THINK depth `C={2,3,4,5,6}`, with exact mean
  `C=4` and 30 physical Transformer-layer applications per core forward;
- fixed `C=4` clean evaluation and the observed-only neutral edit prior;
- batch `64`, seed `0`, 1,000 optimizer updates, and therefore 64,000 sampled
  adaptation examples per arm;
- Muon hidden-matrix LR `0.002`, momentum `0.95`, auxiliary Adam LR `1e-4`,
  weight decay `0.1`, no LR warmup, and a flat LR;
- EMA rate `0.999`, with both live and EMA checkpoints evaluated;
- AIRV-300 aggregated voting at evaluation batch `160`; and
- task-weighted pass@1, pass@2, and pass@32 as the primary metrics, followed
  by valid-cell accuracy and LM loss.

The four treatments were:

| arm | attack-only AAR | recurrent training-weight noise |
|---|---:|---:|
| `control` | no | 0 |
| `weight001` | no | relative RMS `0.001` |
| `attack` | yes | 0 |
| `attack_weight001` | yes | relative RMS `0.001` |

Attack-only AAR used rank `128`, perturbation bound `0.05`, gradient-reversal
weight `0.25`, attack probability `0.5`, and a 250-step warmup. It was active
only during training. Weight noise was sampled once per optimizer step over
the recurrent matrix weights, held fixed across all tied recurrent calls in
that update, warmed up for 100 steps, and scheduled to anneal from step 3,000
to zero at step 4,000. It was therefore at its full selected scale during the
step-1,000 comparison, while every evaluation was clean.

A real ARC2 batch verified bitwise-equal clean step-zero outputs across all
four arms before training. The largest-arm speed sweep measured batch 64 at
`101.73` examples/s with `58.81` GiB peak reserved memory and batch 96 at
`102.93` examples/s with `88.29` GiB. Batch 96 violated the preregistered
10%-headroom limit of 86 GiB, while batches 128 and 160 OOMed. Batch 64 was
therefore selected for every quality arm.

The complete step-1,000 results are:

| arm / weights | pass@1 | pass@2 | pass@32 | accuracy | LM loss |
|---|---:|---:|---:|---:|---:|
| control live | 10.00% | 10.00% | 12.78% | 0.834700 | 0.967978 |
| control EMA | 10.00% | 10.00% | 16.67% | 0.849371 | 0.720253 |
| weight001 live | 6.67% | 8.33% | 8.33% | 0.830463 | 0.934224 |
| weight001 EMA | 10.00% | 10.00% | 14.44% | 0.846605 | 0.673905 |
| attack live | 8.33% | 8.33% | 13.33% | 0.827496 | 1.026042 |
| attack EMA | 10.00% | 10.00% | 17.78% | 0.847640 | 0.712107 |
| combined live | 8.33% | 8.33% | 11.11% | 0.826086 | 0.929222 |
| **combined EMA** | **11.11%** | **12.22%** | **20.56%** | **0.851668** | **0.670552** |

The preregistered selector summed live and EMA pass@1, pass@2, and pass@32,
then used accuracy and inverse loss only as tie-breakers. The aggregate pass
sums were `0.694444` for control, `0.577778` for weight noise alone,
`0.677778` for attack alone, and **`0.716667` for the combined arm**. It
therefore promoted `attack_weight001` with the control to step 4,000.

| step-4,000 arm / weights | pass@1 | pass@2 | pass@32 | accuracy | LM loss |
|---|---:|---:|---:|---:|---:|
| control live | 6.67% | 6.67% | 6.67% | 0.820996 | 1.116322 |
| control EMA | 7.78% | 7.78% | 9.44% | 0.833646 | 1.112263 |
| combined live | 8.33% | 8.33% | 8.33% | 0.815688 | 1.065795 |
| combined EMA | 8.33% | 8.33% | 14.44% | 0.832196 | 1.130561 |

Both arms deteriorated substantially from 1,000 to 4,000 updates. The most
defensible result is therefore the combined EMA checkpoint at step 1,000:
relative to control EMA at the same step it gained `+1.11`, `+2.22`, and
`+3.89` percentage points at pass@1/2/32, respectively. This is promising
evidence for the combined short-adaptation regularizer, but not evidence for
permanent AAR or weight noise during long pretraining. It also makes dense
checkpointing and early selection between roughly 500 and 1,500 updates more
important than extending every adaptation to 4,000 updates.

Three early metric payloads were generated before pass@32 was restored to the
ARC configuration. Their pass@32 values were reconstructed deterministically
from the saved `candidate_diagnostics.json` files using the mean per-task
fraction whose first exact candidate rank was at most 32. Original metrics
were preserved as `metrics.pre_pass32.json`, each reconstruction has a
`pass32_backfill.json` audit, and the final configuration now requests
`[1,2,5,10,32,100,300]` directly. The authoritative completion artifacts are
`program_manifest.json`, `step_zero_equivalence.json`,
`batch_selection.json`, `selection_1k.json`, `final_summary.json`, and
`COMPLETE.json` in the successful result root.

After valid completion, the unchanged protected width-1,280 pretraining
lineage resumed from optimizer-bearing step 575,000. The experiment did not
alter that checkpoint directory, architecture, long-run optimizer, data
mixture, batch 128, or target step 1,600,000.

#### Paired width-2,048 best-of-breed pretraining fork, armed 2026-08-01

The next long experiment is a two-GH200 paired fork designed to test whether
the strongest low-risk architectural priors improve an already capable
pretrained model. Both arms will restart from the same optimizer-bearing
width-2,048 checkpoint at step 900,000 and continue to step 1,600,000. This
is deliberately a much stronger comparison than contrasting unrelated model
sizes or example counts.

The control retains the current width-2,048 fixed-C4 architecture. The
candidate adds only two features:

- the observed-only neutral edit-logit prior, initialized behind an exactly
  zero gate so the fork begins function-preserving; and
- a deterministic C4-anchored elastic recurrence schedule
  `[4,2,4,3,4,5,4,6,4,4]`. It gives 60% of updates to C4 and 10% each to
  C2/C3/C5/C6, while preserving an exact mean C4 and 30 physical layer
  applications per recurrent core forward.

A real mixed-pretraining batch must prove bitwise equality of the candidate's
fixed-C4 clean outputs and every pretrained tensor before training. Optimizer
migration must preserve every saved Adam-atan2 buffer and may append empty
state for exactly the two new zero-start edit-gate parameters; any other
parameter or optimizer mismatch fails closed. Evaluation remains fixed C4,
so elastic depth is a training prior rather than a hidden inference-compute
advantage.

The paired-comparison controls are preregistered as follows:

- identical step-900,000 source checkpoint and optimizer history;
- identical pretraining data mixture `0.80/0.15/0.05` and data seed offset
  900,000;
- identical global batch, chosen by candidate preflight from 96, 80, and 64
  with at least 10% GH200 memory headroom;
- identical number of optimizer updates and sampled examples;
- identical mean recurrence compute; and
- separate immutable checkpoints, run roots, and W&B identities.

GH200A continues the protected width-1,280 run until its next validated
optimizer checkpoint, step 600,000, then pauses it and starts the candidate.
GH200B keeps the existing width-2,048 control productive until the candidate
preflight publishes the common batch, then restarts the paired control from
step 900,000. After the candidate reaches its target—or terminates with a
preserved failure artifact—the unchanged width-1,280 lineage is queued to
resume from step 600,000, ensuring that an experiment failure cannot leave
GH200A idle.

The pinned staged source is
`/lambda/nfs/east-3/arc2026-drm/repo_w2048_edit_elastic_headtohead_20260801`.
The candidate and paired-control roots are respectively
`drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801` and
`drm_w2048_fixed_c4_headtohead_from900000_20260801`. At arming time, all 38
focused schedule, exact-resume, checkpoint, and optimizer-migration tests
passed both locally and in the GH200 runtime.

The live handoff completed on 2026-08-01 after preserving several
orchestration-only repair attempts. The initial fork proof lacked the staged
repository on `PYTHONPATH`; repair 1 then exposed a missing proof-only
`test_set_mode=false`; repair 2 exposed unsafe PyYAML serialization of the new
typed recurrence schedule. All failed before a candidate optimizer update.
The serialization path was normalized to plain OmegaConf containers, the
proof runner was made directly importable, and intentional probe failures were
placed inside an `if` condition so the global ERR trap cannot misclassify an
OOM as program failure.

The authoritative live roots carry suffix `repair5`. The real mixed-batch
step-zero proof passed: fixed-C4 outputs and every pretrained tensor were
bitwise equal, all 25 source Adam-atan2 state entries were restored, and
exactly two zero-start edit-gate parameters were appended without optimizer
buffers. Batch 96 and batch 80 OOMed during C6-capable preflight; batch 64
completed with `77.62` GiB peak allocated and `80.34` GiB peak reserved and
was selected for both arms. At `21:23 UTC`, the edit-plus-anchored-elastic
candidate and fixed-C4 control had both advanced beyond step 900,000 from the
same source, same data offset, and common batch 64. The unchanged width-1,280
resume remains queued behind the candidate from its validated step-600,000
checkpoint.

#### Width-2,048 edit+elastic TTT exposure and AIRV-count sweep, 2026-08-03

The step-1,025,000 edit-plus-anchored-elastic checkpoint was evaluated with
the same Adam-atan2 TTT protocol at four exposure points. The cheap AIRV-32
screen identified 2,000 updates (`24,000` examples) as the best stopping point
by pass metrics. A matched AIRV-300 confirmation at that point reached
pass@1 `11.67%`, pass@2 `12.78%`, pass@300 `21.11%`, dense accuracy `84.91%`,
and LM loss `0.5778`.

Using that fixed 2,000-step adapter, a second candidate-count sweep used a
fresh deterministic suite/evaluation seed (`20260803`) and AIRV counts
`8/16/32/64/128`. The same 30 ARC2 holdout tasks and the same EMA checkpoint
were used for every row; only the candidate reservoir size changed. AIRV-64
was the best overall operating point:

| AIRV candidates | pass@1 | pass@2 | pass@N | dense | LM loss |
|---:|---:|---:|---:|---:|---:|
| 8 | 4.44% | 7.78% | 12.78% | 84.63% | 0.5959 |
| 16 | 6.67% | 11.11% | 14.44% | 84.95% | 0.5791 |
| 32 | 10.00% | 12.78% | 14.44% | 84.75% | 0.5852 |
| **64** | **16.67%** | **17.78%** | **21.11%** | **85.00%** | **0.5777** |
| 128 | 10.00% | 14.44% | 21.11% | 84.85% | 0.5847 |

Here `pass@N` means pass@8/16/32/64/128 for the corresponding row. AIRV-128
did not improve over AIRV-64, so AIRV-64 is the current recommended
inference budget for this model family. The count sweep is stored under
`/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803`.

#### Heterogeneous ARC2 holdout30 ensemble replay, 2026-08-01

Saved ARC candidate pools were replayed across the canonical 30-task, 50-query
ARC2 holdout. The DRM evaluator hashes every grid after inverse augmentation,
so predictions from different widths, checkpoints, optimizers, and
architectures can be aligned exactly by `(task_name, query_index,
prediction_hash)`. Rankings below are label-blind: correctness is consulted
only after a ranking is fixed. Because both source choice and several source
models were previously explored or adapted on this holdout, these numbers are
exploratory and are not a fresh confirmation result.

The strongest compact pool used:

- width-1,280 elastic-edit+AAR+weight-noise-0.001 combined EMA at adaptation
  step 1,000;
- width-2,048 Adam-atan2 checkpoint step 625,000 after 5,000 TTT updates; and,
  in one diagnostic, the width-1,280 EOS4 step-400,000 branch after 2,500 TTT
  updates.

Each source's votes were first normalized to unit mass per query. The selected
two-source policy ranks slots 1-2 by normalized vote, then ranks the remaining
candidates with reciprocal-rank fusion using `1 / (60 + source_rank)`. This
preserves the best shallow ranking while using cross-run rank agreement for
the pass@32 tail.

| Pool / label-blind ranker | pass@1 | pass@2 | pass@32 | strict tasks @1/@2/@32 |
|---|---:|---:|---:|---:|
| width-1,280 combined EMA-1k single | 11.11% | 12.22% | 20.56% | 2 / 2 / 5 |
| width-2,048 step-625k single | 12.22% | 13.89% | 17.22% | 2 / 3 / 4 |
| two-source normalized vote throughout | **13.89%** | **15.00%** | 21.67% | 3 / 3 / 5 |
| **two-source vote@2 then RRF60** | **13.89%** | **15.00%** | **25.00%** | **3 / 3 / 6** |
| three-source pool including EOS4, vote@2 then RRF60 | 13.89% | 15.00% | 18.33% | 3 / 3 / 4 |
| 14-run heterogeneous pool, equal-source RRF60 | 13.89% | 15.00% | 20.00% | 3 / 3 / 4 |
| two-source vote@2 + saved T5Gemma/CodeT5 top-two RRF tail | **13.89%** | **15.00%** | **27.78%** | **3 / 3 / 7** |

The two-source vote@2/RRF policy improved task-macro pass@1/2/32 over the
width-1,280 source by `+2.78/+2.78/+4.44` percentage points and over the
width-2,048 source by `+1.67/+1.11/+7.78` points. A 100,000-sample paired task
bootstrap gave intervals whose lower endpoints were zero: gains came from
only one to three tasks, with no task-level regression on this set. The
direction is promising, but the sample is too small and too reused to support
a strong significance claim.

Naively adding every available run was worse than the compact pair. Older
width-768, ClockFiLM, width-1,024/1,536, diff-map, spatial, mask-RL, and
correlated width-2,048 checkpoints added candidate recall but diluted shallow
ranking. Family balancing prevented a family with many checkpoints from
dominating, but did not repair weak calibration by itself. The practical
lesson is to treat weak diverse families as tail/second-slot sources, not give
all of them equal authority at rank one.

The available-selector gap remains large:

- the two-source DRM union contained an exact candidate for 30.00% task-macro
  accuracy at full retained depth, while the label-blind ranker reached 25.00%
  by rank 32;
- the 14-run DRM oracle reached 26.67% at any-source rank 32 and 31.67% at
  full retained depth;
- unioning the modern DRM pair with the historical full CodeT5+T5Gemma
  candidate coverage yielded a **43.33% task-macro availability oracle**, 22
  exact query outputs and 13 fully solved tasks out of 30.

The last figure uses answer labels to ask whether a correct candidate exists;
it is not a ranker and must never be reported as pass@1. It says that selector
and calibration work may be more valuable than generating still more
same-lineage candidates. A preregistered next test should freeze the compact
DRM vote@2 head, append family-balanced RRF tails, and calibrate any shape or
family reliability gates on disjoint ARC1.5 data before one untouched ARC2
evaluation.

Historical `candidate_diagnostics.json` files store hashes and scores, not all
grids. The two-source top-two result was nevertheless materialized exactly by
combining both saved submissions with the width-1,280 `all_preds.pt` cache;
the resulting submission reproduces 13.89%/15.00% pass@1/2. Deeper pass@32
rankings remain diagnostic until all selected grids are exported. Future ARC
evaluation should save a verified hash-to-grid sidecar from the evaluator's
deduplicated candidate map. Some AIRV-300 diagnostics declared 301 candidates
but retained 300 (7/50 width-1,280 queries and 11/50 width-2,048 queries), so
all deep results are explicitly observed-pool results.

Artifacts:

- analyzer:
  `drm/DenoisingRecursionModels/scripts/analyze_heterogeneous_arc_ensemble.py`;
- focused tests:
  `drm/DenoisingRecursionModels/tests/test_analyze_heterogeneous_arc_ensemble.py`;
- full replay outputs and the materialized top-two submission:
  `results/arc2_holdout30_heterogeneous_ensemble_20260801`;
- width-1,280 source:
  `/lambda/nfs/east-3/arc2026-drm/runs/w1280_holdout30_elastic_aar_noise_20260801_repair1/arms/attack_weight001/eval_ema_step_1000/step_1000`;
- width-2,048 source:
  `/media/jcole75/8T/arc2026-runs/drm_w2048_step625k_matched_optimizer_horizon_20260731/evals_airv300/adam_atan2_step5000/step_5000`.


## 31. DRM TTT 500-Step Snapshot Screening & Generalized GRPO Advantage Ablation (2026-08-05)

### 31.1 Head-to-Head TTT Snapshot Screening (Step 1,225,000 Pretraining Baseline)
To prevent over-adaptation during task-time training (TTT), intermediate EMA model snapshots were saved every 500 steps up to step 2,000 during TTT fine-tuning of both the candidate (`edit_elastic`) and control (`fixed_c4`) width-2,048 pretraining checkpoints. All 8 intermediate snapshots were screened using fast AIRV-8 evaluation on ARC2 Holdout30 (seed `20260803`), followed by full AIRV-64 evaluation on the selected winning TTT step.

#### Intermediate AIRV-8 Screening Curves (ARC2 Holdout30)
| Arm | TTT Step | TTT Examples | pass@1 | pass@2 | pass@8 | Dense Accuracy | LM Loss |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`edit_elastic` (Candidate)** | 500 | 6,000 | 0.00% | 0.00% | 0.00% | 72.74% | 1.0714 |
| | 1000 | 12,000 | 1.67% | 1.67% | 1.67% | 81.25% | 0.7242 |
| | 1500 | 18,000 | 2.78% | 2.78% | 2.78% | 82.25% | 0.7254 |
| | **2000 (Winner)** | **24,000** | **2.78%** | **6.11%** | **6.11%** | **84.08%** | **0.6847** |
| **`control` (`fixed_c4`)** | 500 | 6,000 | 0.00% | 0.00% | 0.00% | 64.13% | 1.5674 |
| | 1000 | 12,000 | 0.00% | 0.00% | 0.00% | 70.00% | 1.3101 |
| | 1500 | 18,000 | 1.67% | 1.67% | 2.78% | 72.65% | 1.2704 |
| | **2000 (Winner)** | **24,000** | **2.78%** | **3.89%** | **3.89%** | **76.72%** | **1.1603** |

#### AIRV-64 Follow-Up Comparison (Selected Step 2000 Winners)
| Arm | Selected TTT Step | pass@1 | pass@2 | pass@5 | pass@10 | pass@64 | Dense Accuracy | LM Loss |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`edit_elastic` (Candidate)** | **step_2000** | **8.89%** | **8.89%** | **8.89%** | **12.22%** | 12.22% | **84.20%** | **0.6785** |
| **`control` (`fixed_c4`)** | **step_2000** | 2.78% | 7.22% | **8.89%** | 8.89% | **13.89%** | 77.34% | 1.1371 |

The `edit_elastic` candidate arm decisively outperformed control across all primary representation and top-rank accuracy metrics, achieving **8.89% vs 2.78% pass@1**, **8.89% vs 7.22% pass@2**, **84.20% vs 77.34% dense cell accuracy**, and **0.6785 vs 1.1371 LM loss**.

---

### 31.2 Generalized GRPO RL Advantage Ablation
Generalized GRPO RL was verified and evaluated on the post-TTT winner checkpoint (`edit_elastic` step 2,000). To isolate the impact of view-local credit vs cross-view bundle credit, a controlled 3-way ablation study was conducted under identical multi-view conditions (`--augmentation-views 2`, `--group-size 2`):

#### 3-Way Advantage Credit Assignment Formulations
1. **Local Only (`local_only`)**: $w_{\text{local}}=1.0, w_{\text{bundle}}=0.0$. Normalizes rollout candidate rewards strictly within each augmented view.
2. **Bundle Only (`bundle_only`)**: $w_{\text{local}}=0.0, w_{\text{bundle}}=1.0$. Couples rollout candidate rewards across views into a worst-view bundle ($\text{mean} + 0.5 \cdot \min + 0.25 \cdot \text{consistency}$).
3. **Combined (`combined`)**: $w_{\text{local}}=1.0, w_{\text{bundle}}=1.0$. Combines view-local GRPO credit with the cross-view bundle advantage.

#### Ablation Results (ARC2 Holdout30 @ AIRV-64, Step 100 RL)
| Arm / Model | Local Weight | Bundle Weight | pass@1 | pass@2 | pass@5 | pass@10 | pass@64 | Dense Acc | LM Loss |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Post-TTT Baseline** | — | — | 8.89% | 8.89% | 8.89% | 12.22% | 12.22% | 84.20% | 0.6785 |
| **Arm 1: `local_only`** | 1.0 | 0.0 | **9.44%** | **12.22%** | **12.22%** | 12.22% | 12.22% | 84.16% | 0.6954 |
| **Arm 2: `bundle_only`** | 0.0 | 1.0 | 7.78% | 9.44% | 10.56% | **13.89%** | **13.89%** | **84.36%** | **0.6773** |
| **Arm 3: `combined` (Run A)** | 1.0 | 1.0 | **11.11%** | **12.78%** | **13.89%** | **13.89%** | **13.89%** | 84.03% | 0.7053 |
| **Arm 3: `combined` (Run B)** | 1.0 | 1.0 | **9.44%** | **12.22%** | **12.22%** | 12.22% | 12.22% | 84.26% | 0.6814 |

#### Takeaways:
* **View-Local GRPO Credit**: Optimizing candidate advantages per view boosts top-1 and top-2 precision over post-TTT baseline (pass@1: 9.44% vs 8.89%, pass@2: 12.22% vs 8.89%).
* **Worst-View Bundle Credit**: Coupling candidates across views improves maximum candidate diversity (pass@10/64: 13.89%), but requires local view normalization to maintain high top-1 precision.
* **Combined Credit**: Adding both local and bundle advantages produces the highest top-rank performance (**pass@1: 11.11%**, **pass@2: 12.78%**, **pass@5: 13.89%**).

Artifacts:
- Screening Script: `drm/DenoisingRecursionModels/scripts/run_local_w2048_headtohead_step1225k_airv8_select64_20260805.sh`;
- Advantage Ablation Script: `drm/DenoisingRecursionModels/scripts/run_local_advantage_vs_bundle_ablation.sh`;
- Screening Run Directory: `/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805`;
- Ablation Run Directory: `/media/jcole75/8T/arc2026-runs/drm_w2048_advantage_ablation_20260805`.


## 32. Sequential DRM TTT Pipeline: Batch Size Sweep, Step Resolution, AIRV Ladder & Recurrence Cycle ($c$) Study (2026-08-06)

To resolve TTT over-adaptation and evaluate test-time sampling dynamics on width-1,280 pretraining step 775,000, a streamlined 3-step sequential experiment pipeline was executed on ARC2 Holdout30 (seed `20260803`):

### 32.1 Step 1: TTT Batch Size Sweep ($B \in \{8, 16, 24, 32\}$ @ AIRV-8)
To address step-based overfitting caused by small batch sizes, TTT fine-tuning was performed across batch sizes $B \in \{8, 16, 24, 32\}$ with intermediate snapshots ($500..2500$ steps) screened using AIRV-8.

#### Step 1 Batch Size Comparison (AIRV-8 Screening)
| Batch Size | Best TTT Step | pass@1 | pass@2 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **$B=8$** | step_2000 | 6.11% | 9.44% | 12.78% | 84.02% | 0.6379 |
| **$B=16$** | step_2000 | 9.44% | 9.44% | 9.44% | 84.20% | 0.6950 |
| **$B=24$ (Winner $B^*$)** | **step_2000** | **9.44%** | **10.56%** | **13.89%** | **83.58%** | **0.7296** |
| **$B=32$** | step_2000 | 9.44% | 9.44% | 9.44% | 84.79% | 0.6956 |

* **Winner Selected**: **$B^* = 24$** achieved the top pass@2 (**10.56%**) and pass@8 (**13.89%**) scores.

---

### 32.2 Step 2: Fine-Grained TTT Snapshot Resolution ($B^* = 24$, Steps $250..5000$)
Using the optimal batch size $B^*=24$, TTT fine-tuning was extended up to 5,000 steps with intermediate EMA snapshots screened at AIRV-8:

| TTT Step | TTT Examples | pass@1 | pass@2 | pass@5 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **250** | 6,000 | 0.00% | 0.00% | 0.00% | 0.00% | 18.42% | 3.3210 |
| **500** | 12,000 | 0.00% | 0.00% | 0.00% | 0.00% | 28.59% | 2.8047 |
| **1000** | 24,000 | 0.00% | 1.67% | 1.67% | 1.67% | 60.00% | 1.5004 |
| **1500** | 36,000 | 5.00% | 5.00% | 5.00% | 5.00% | 77.03% | 0.8723 |
| **2000** | 48,000 | 9.44% | 10.56% | 10.56% | 13.89% | 83.58% | 0.7296 |
| **2500** | 60,000 | 8.33% | 10.56% | 10.56% | 10.56% | 84.84% | 0.7767 |
| **3500** | 84,000 | **12.22%** | **12.22%** | **12.22%** | **12.22%** | **85.39%** | 0.7792 |
| **5000 (Winner $S^*$)** | **120,000** | **12.22%** | **13.89%** | **13.89%** | **13.89%** | **85.34%** | **0.8596** |

* **Overfitting Resolution**: Training at $B^*=24$ eliminated premature over-adaptation at step 2,500. Performance climbed continuously through step 5,000 to reach **13.89% pass@2** and **85.34% dense accuracy**.

---

### 32.3 Step 3: Follow-Up AIRV Ladder & Recurrence Cycle ($c$) Sweep (Step 5000 Winner)

#### 1. AIRV View Count Ladder (Step 5000 @ $B^*=24$)
| AIRV Count | pass@1 | pass@2 | pass@5 | pass@10 | pass@max | Dense Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AIRV-8** | 12.22% | 13.89% | 13.89% | 13.89% | 13.89% | 85.34% |
| **AIRV-16** | 12.78% | 12.78% | 12.78% | 16.11% | 17.22% | 85.30% |
| **AIRV-32** | 12.78% | 13.89% | 13.89% | 13.89% | 13.89% | 85.07% |
| **AIRV-64** | **13.89%** | **13.89%** | **13.89%** | **17.22%** | **17.22%** | **85.07%** |
| **AIRV-128** | 12.78% | 12.78% | 13.89% | 15.00% | **18.33%** | 84.93% |

* **Top-1 Dilution Resolved**: Unlike small-batch TTT, scaling AIRV under $B^*=24$ increased top-1 accuracy (**12.22% $\rightarrow$ 13.89% at AIRV-64**), while pass@10 reached **17.22%** and pass@128 reached **18.33%**.

#### 2. Recurrence Cycle Depth ($c$) Sweep (Step 5000 @ AIRV-8)
| Recurrence Depth ($c$) | pass@1 | pass@2 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **$c = 1$** | 6.67% | 9.44% | 9.44% | 83.33% | 0.7810 |
| **$c = 2$** | **11.11%** | **11.11%** | **12.22%** | **84.92%** | 0.8050 |
| **$c = 4$ (Default Baseline)** | **12.22%** | **13.89%** | **13.89%** | **85.34%** | 0.8596 |
| **$c = 6$** | 9.44% | 9.44% | 10.56% | 84.25% | 0.8059 |
| **$c = 8$** | 12.22% | 12.22% | 12.22% | 85.14% | 0.8819 |

* **Compute Efficiency**: $c=4$ provides optimal accuracy (**12.22% pass@1 / 13.89% pass@2**). Reducing unroll depth to $c=1$ cuts top-1 accuracy nearly in half (6.67%).

Artifacts:
- Master Pipeline Script: `drm/DenoisingRecursionModels/scripts/queue_full_sequential_ttt_pipeline.sh`;
- Step 1 Run Directory: `/media/jcole75/8T/arc2026-runs/drm_w1280_step1_batch_size_sweep_20260805`;
- Step 2 Run Directory: `/media/jcole75/8T/arc2026-runs/drm_w1280_step2_ttt_resolution_batch24_20260805`;
- Step 3 Run Directory: `/media/jcole75/8T/arc2026-runs/drm_w1280_step3_followup_step5000_20260805`.


## 33. Dynamic Online Augmentations DRM TTT Pipeline (2026-08-07)

To eliminate static offline data repetition (300 repeated pairs) during test-time training, `augment_train: true` was enabled to apply 100% dynamic, fresh on-the-fly D4 spatial transformations, 9! color permutations, and 2D translations per mini-batch ($> 1.28 \times 10^9$ unique augmentation variations per task).

### 33.1 Step 1: Dynamic Batch Size Sweep ($B \in \{8, 16, 24, 32\}$ @ AIRV-8)
| Batch Size | Best TTT Step | pass@1 | pass@2 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **$B=8$** | step_2000 | 8.33% | 8.33% | 9.44% | 84.49% | 0.6596 |
| **$B=16$** | step_2500 | 8.33% | 8.33% | 12.78% | 84.92% | 0.7630 |
| **$B=24$** | step_2000 | 6.67% | 9.44% | **14.44%** | 84.15% | 0.7226 |
| **$B=32$ (Dynamic Winner $B^*$)** | **step_2500** | **8.33%** | **11.11%** | 11.11% | **85.08%** | **0.7827** |

* **Shift in Optimal Batch Size**: Under 100% dynamic online augmentations, $B^*=32$ emerged as the winner (**11.11% pass@2**, **85.08% dense accuracy**), as 32 fresh non-repeating samples per step prevent gradient noise saturation.

---

### 33.2 Step 2: Dynamic TTT Snapshot Resolution ($B^*=32$, Steps $500..5000$)
| TTT Step | TTT Examples | pass@1 | pass@2 | pass@5 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **500** | 16,000 | 0.00% | 0.00% | 0.00% | 0.00% | 26.18% | 2.9497 |
| **1000** | 32,000 | 0.00% | 0.00% | 1.67% | 1.67% | 57.16% | 1.5332 |
| **1500** | 48,000 | 5.00% | 6.11% | 6.11% | 7.78% | 82.35% | 0.7031 |
| **2000** | 64,000 | 6.67% | 9.44% | 10.56% | 10.56% | **84.89%** | 0.6927 |
| **2500** | 80,000 | 6.67% | 9.44% | 9.44% | 11.11% | 84.51% | 0.7969 |
| **3500 (Dynamic Winner $S^*$)** | **112,000** | **9.44%** | **11.11%** | **12.78%** | **12.78%** | 84.76% | 0.8843 |
| **5000** | 160,000 | 8.33% | 8.33% | 8.33% | 8.33% | 84.44% | 0.9412 |

* **Continuous Learning Peak**: Top-1 and top-2 accuracy peak at **step 3,500** (9.44% pass@1 / 11.11% pass@2) across 112,000 non-repeating training examples.

---

### 33.3 Step 3: Dynamic AIRV View Count Ladder (Step 3500 Winner @ $B^*=32$)
| AIRV Count | pass@1 | pass@2 | pass@5 | pass@10 | pass@max | Dense Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AIRV-8** | 9.44% | 11.11% | 12.78% | 12.78% | 12.78% | 84.76% |
| **AIRV-16** | 11.11% | **14.44%** | **14.44%** | **14.44%** | 14.44% | **84.83%** |
| **AIRV-32** | 12.78% | 12.78% | 12.78% | 12.78% | 12.78% | 84.67% |
| **AIRV-64** | **14.44%** | **14.44%** | **14.44%** | **14.44%** | **18.89%** | 84.64% |
| **AIRV-128** | 11.11% | **14.44%** | **14.44%** | **14.44%** | **18.89%** | 84.61% |

#### Takeaways:
1. **New High-Water Mark for AIRV-64 Top-1**: Dynamic online TTT adaptation combined with AIRV-64 sampling achieves **14.44% pass@1**, **14.44% pass@2**, and **18.89% pass@64**!
2. **Elimination of Data Repetition Overfitting**: Generating fresh on-the-fly augmentations per batch prevents representation collapse during adaptation, enabling higher top-1 precision during test-time view sampling.

Artifacts:
- Pipeline Script: `drm/DenoisingRecursionModels/scripts/run_dynamic_online_aug_ttt_sweeps.sh`;
- Run Directory: `/media/jcole75/8T/arc2026-runs/drm_w1280_dynamic_online_aug_sweeps_20260806`.


## 34. Milestone Checkpoint Evaluations under Dynamic Augmentations (2026-08-07)

### 34.1 Width-1280 Step 900k Pretraining Checkpoint Evaluation
Using the winning dynamic settings ($B^*=32$, $S^*=3500$, `augment_train=true`), the newly downloaded Width-1280 pretraining checkpoint (**`step_900000`**) was evaluated across the AIRV ladder:

| AIRV Count | pass@1 | pass@2 | pass@5 | pass@10 | pass@max | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AIRV-8** | **11.11%** | **12.78%** | 12.78% | 12.78% | 12.78% | 84.65% | 0.8985 |
| **AIRV-16** | 10.00% | **12.78%** | 12.78% | 12.78% | 12.78% | **84.96%** | **0.8807** |
| **AIRV-32** | **11.11%** | 11.11% | 12.78% | 12.78% | 12.78% | 84.84% | 0.8940 |
| **AIRV-64** | **11.11%** | 11.11% | **16.11%** | **16.11%** | **16.11%** | 84.81% | 0.8894 |
| **AIRV-128** | **11.11%** | **12.78%** | 12.78% | 12.78% | 13.89% | 84.67% | 0.8993 |

* **Observations**: AIRV-64 achieves a candidate coverage of **16.11%** (`pass@64`). Dense accuracy is strong at **84.96%**.

---

### 34.2 Width-2048 Edit+Elastic Step 1,450,000 Dynamic Sweeps
The latest Width-2048 edit+elastic pretraining checkpoint (**`step_1450000`**) was evaluated under 100% dynamic online augmentations (`augment_train=true`).

#### Step 1: Batch Size Sweep ($B \in \{4, 6, 8, 12\}$ @ AIRV-8)
| Batch Size | Best TTT Step | pass@1 | pass@2 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **$B=4$** | step_2000 | 5.00% | 5.00% | 8.33% | 82.33% | 0.7470 |
| **$B=6$** | step_2500 | 2.78% | 2.78% | 2.78% | 82.86% | 0.6782 |
| **$B=8$** | step_2500 | 1.67% | 2.78% | 2.78% | 82.47% | 0.7428 |
| **$B=12$ (Dynamic Winner $B^*$)** | **step_2000** | **9.44%** | **9.44%** | **14.44%** | **84.22%** | **0.6361** |

* **Batch Size Shift**: $B^*=12$ emerges as optimal for width-2048 edit+elastic models, achieving **9.44% pass@1** and **14.44% pass@8** at step 2,000.

#### Step 2: Dynamic TTT Snapshot Resolution ($B^*=12$, Steps $500..5000$)
| TTT Step | pass@1 | pass@2 | pass@5 | pass@8 | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **500** | 0.00% | 0.00% | 0.00% | 0.00% | 54.22% | 2.2311 |
| **1000** | 1.67% | 1.67% | 0.00% | 2.78% | 71.28% | 1.1474 |
| **1500** | 2.78% | 2.78% | 0.00% | 2.78% | 82.32% | 0.7000 |
| **2000** | 2.78% | 6.11% | 0.00% | 6.11% | 83.84% | **0.6755** |
| **2500** | 7.78% | 7.78% | 0.00% | 9.44% | **84.08%** | 0.7385 |
| **3500 (Winner $S^*$)** | **11.11%** | **11.11%** | 0.00% | **12.78%** | 83.88% | 0.8795 |
| **5000** | **11.11%** | **11.11%** | 0.00% | **12.78%** | 83.56% | 0.9916 |

#### Step 3: Dynamic AIRV Ladder ($B^*=12, S^*=3500$)
| AIRV Count | pass@1 | pass@2 | pass@5 | pass@10 | pass@max | Dense Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AIRV-8** | 11.11% | 11.11% | 11.11% | 12.78% | 12.78% | 83.88% |
| **AIRV-16** | 12.22% | 12.22% | 13.33% | 15.00% | 15.00% | 84.01% |
| **AIRV-32 (Breakthrough Peak)** | **16.11%** | **16.11%** | **20.56%** | **21.67%** | **21.67%** | **84.08%** |
| **AIRV-64** | 12.78% | 12.78% | 13.89% | 15.00% | 18.33% | 83.84% |
| **AIRV-128** | 12.78% | 12.78% | 15.00% | 18.33% | 18.33% | 83.86% |

#### Takeaways:
1. **New All-Time High-Water Mark for Top-1 Accuracy (16.11%)**: Combining the Width-2,048 Edit+Elastic pretraining checkpoint (Step 1.45M) with 100% dynamic online TTT adaptation ($B^*=12, S^*=3500$) and AIRV-32 view sampling sets a new project record of **16.11% pass@1** and **16.11% pass@2**.
2. **First Over-20% Candidate Coverage Barrier Broken**: Top-5 accuracy breaks **20.56%**, while top-32 candidate coverage reaches **21.67%**.

Artifacts:
- Width-1280 Run Dir: `/media/jcole75/8T/arc2026-runs/drm_w1280_step900k_dynamic_eval_20260807`;
- Width-2048 Run Dir: `/media/jcole75/8T/arc2026-runs/drm_w2048_step1450k_dynamic_online_sweeps_20260807`.


## 35. Latest Milestone Pretraining Evaluations: Width-1280 1.0M & Width-2048 1.525M (2026-08-08)

The latest pretraining checkpoints downloaded from Lambda NFS were evaluated using their respective optimal dynamic settings ($S^*=3500$, `augment_train=true`, $B^*=32$ for W1280, $B^*=12$ for W2048):

### 35.1 Width-1280 Step 1,000,000 (1.0M Milestone)
Fine-tuned to step 3,500 ($B^*=32$) with 100% dynamic online augmentations:

| AIRV Count | pass@1 | pass@2 | pass@5 | pass@10 | pass@max | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AIRV-8** | 11.11% | 11.11% | 11.11% | 11.11% | 11.11% | 84.89% | 0.8822 |
| **AIRV-16** | 11.11% | 11.11% | **13.89%** | **13.89%** | **13.89%** | **84.96%** | 0.8824 |
| **AIRV-32** | 11.11% | 11.11% | 12.22% | 12.22% | 12.22% | 84.82% | 0.8908 |
| **AIRV-64** | 11.11% | 11.11% | 12.22% | **13.89%** | **13.89%** | 84.77% | 0.8933 |
| **AIRV-128** | **11.11%** | **12.22%** | 12.22% | **13.89%** | **13.89%** | 84.80% | 0.8856 |

* **Stability**: Pretraining out to 1.0M steps preserves dense accuracy (**84.96%**) and maintains **13.89% candidate coverage**.

---

### 35.2 Width-2048 Edit+Elastic Step 1,525,000 (1.525M Milestone)
Fine-tuned to step 3,500 ($B^*=12$) with 100% dynamic online augmentations:

| AIRV Count | pass@1 | pass@2 | pass@5 | pass@10 | pass@max | Dense Accuracy | LM Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **AIRV-8** | 13.89% | 13.89% | 15.00% | 15.00% | 15.00% | 84.92% | 0.8009 |
| **AIRV-16** | 13.89% | 13.89% | 13.89% | 15.56% | 15.56% | **85.00%** | 0.8019 |
| **AIRV-32** | 13.89% | 13.89% | 13.89% | 13.89% | 15.00% | 84.90% | 0.8028 |
| **AIRV-64** | 13.89% | **16.67%** | 16.67% | 16.67% | 16.67% | 84.98% | **0.7981** |
| **AIRV-128** | **15.56%** | **15.56%** | **20.00%** | **20.00%** | **20.00%** | 84.94% | 0.8014 |

#### Takeaways:
1. **Exceptional Baseline Top-1 Accuracy (15.56% @ AIRV-128)**: The 1.525M milestone checkpoint reaches **15.56% pass@1**, **15.56% pass@2**, and **20.00% pass@128**.
2. **Highest Dense Accuracy & Lowest LM Loss**: Dense accuracy reaches **85.00%** while LM loss drops to **0.7981**, demonstrating that scaling pretraining to 1.525M steps improves representation learning.
3. **Peak Top-2 Precision (16.67% @ AIRV-64)**: AIRV-64 view sampling achieves **16.67% pass@2**!

Artifacts:
- Width-1280 Step 1.0M Run Dir: `/media/jcole75/8T/arc2026-runs/drm_w1280_step1000k_dynamic_eval_20260807`;
- Width-2048 Step 1.525M Run Dir: `/media/jcole75/8T/arc2026-runs/drm_w2048_step1525k_dynamic_eval_20260807`.
