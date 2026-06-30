# T5Gemma2 Giotto Submission Optimization Plan, 2026-06-29

## Goal

Use the recent checkpoint evals and the latest Kaggle submission result to tune
the T5Gemma2/Giotto path for a 12-hour L4x4 submission window. The target is not
just to fill wall time; it is to spend GPU time where it most improves exact
top-2 score: task-local TTT adaptation quality, candidate breadth, reranking,
and checkpoint choice.

## Latest Submission Baseline

Kaggle submission table, 2026-06-29:

| Ref | Description | Public score | Runtime note |
| --- | --- | ---: | --- |
| `54153941` | `Notebook t5g2 tbs4,2 CP6 DR4 evbs20 4->6EV chpt 50 safe crp | Version 3` | `9.58` | user-observed scored rerun completed just over 6h |
| `54125653` | `Notebook t5g2 1b1b CP6 DR4 evbs20 425k TS | Version 1` | `8.33` | prior T5Gemma2/Giotto-style submission |

Current submission settings to preserve as the baseline:

```text
T5GEMMA2_MODEL_DATASET=t5gemma2-1b-longmix-chunk0050-adapter
T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=6
T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE=4
T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=16
T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=16
T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=true
T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS=6
T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS=4
T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=256
T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4=true
T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=8
T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS=1
T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE=20
T5GEMMA2_1B_SAFE_UNIFORM_CROP=1
T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP=1
```

Key implication: `TTT_MAX_ITEMS=256` with train batch `8` gives only about 32
optimizer updates per task-local TTT unit. The 6-hour runtime is partly because
we are using larger batches, not necessarily because the model has found the
best adaptation point.

## Recent Checkpoint Signals

The recent checkpoint evals are normal TTT/AIRV holdout30 reports, not the exact
Giotto submission path, but they identify checkpoint-sensitive tasks and support
choosing a compact diagnostic set.

Most relevant late checkpoint rows:

| Chunk | Step | Top1 | Top2 | Top-max | Pixel@2 | Duration |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 600000 | `3/30` | `5/30` | `7/30` | `0.858` | `3.16h` |
| 49 | 612500 | `3/30` | `5/30` | `8/30` | `0.865` | `3.23h` |
| 50 | 625000 | `1/30` | `1/30` | `3/30` | `0.859` | `3.22h` |
| 51 | 637500 | `0/30` | `1/30` | `3/30` | `0.869` | `3.21h` |
| 53 | 662500 | `1/30` | `1/30` | `3/30` | `0.871` | `3.19h` |
| 55 | 687500 | `1/30` | `1/30` | `2/30` | `0.882` | `3.31h` |

Chunk 50 improved the public Giotto submission versus the prior run, but the
holdout30 checkpoint evals do not show it as the strongest local checkpoint.
Chunk 49 remains the first checkpoint comparison to run.

## Five-Output Diagnostic Set

Solved challenge frequency across the recent checkpoint JSON reports:

| Challenge | Test outputs | Top1 hits | Top2 hits | Top-max hits | Use |
| --- | ---: | ---: | ---: | ---: | --- |
| `7666fa5d` | 1 | 17 | 23 | 39 | stable positive |
| `7b0280bc` | 1 | 5 | 13 | 41 | stable positive, ranking-sensitive |
| `b6f77b65` | 3 | 0 | 0 | 7 | hard top-max-only signal |
| `78332cb0` | 2 | 0 | 0 | 13 | good alternate, but makes 6+ outputs with the stable positives |
| `36a08778` | 2 | 0 | 0 | 3 | weaker alternate |
| `53fb4810` | 1 | 0 | 0 | 1 | diversity alternate |

Primary diagnostic subset, exactly five test outputs:

```text
TEST_MODE_TASK_IDS=7666fa5d,7b0280bc,b6f77b65
TEST_MODE_NUM_TASKS=3
```

This expands to:

```text
7666fa5d_0
7b0280bc_0
b6f77b65_0
b6f77b65_1
b6f77b65_2
```

Alternate five-output diversity subset:

```text
TEST_MODE_TASK_IDS=7666fa5d,7b0280bc,78332cb0,53fb4810
TEST_MODE_NUM_TASKS=4
```

Use the primary subset first because `b6f77b65` has a stronger repeated
top-max-only signal than `53fb4810`.

## Code Changes Made For Tuning

Giotto config now exposes behavior-preserving knobs:

```text
T5GEMMA2_1B_GIOTTO_LEARNING_RATE
T5GEMMA2_1B_GIOTTO_EARLY_STOP_ENABLED
T5GEMMA2_1B_GIOTTO_EARLY_STOP_METRIC
T5GEMMA2_1B_GIOTTO_EARLY_STOP_MODE
T5GEMMA2_1B_GIOTTO_EARLY_STOP_PATIENCE
T5GEMMA2_1B_GIOTTO_EARLY_STOP_WARMUP_STEPS
T5GEMMA2_1B_GIOTTO_EARLY_STOP_MIN_DELTA
T5GEMMA2_1B_GIOTTO_EARLY_STOP_TRAIN_UNTIL_STOP
T5GEMMA2_1B_GIOTTO_EARLY_STOP_MAX_STEPS
```

The new diagnostic runner is:

```bash
scripts/run_t5gemma2_giotto_submission_tune_5items.sh
```

Available cases:

```text
baseline_current
scoring_identity_current
scoring_off_current
ttt128_current
ttt128_scoring_identity
ttt192_current
ttt192_scoring_identity
chunk49_current
ttt512_bs4_lr5e5
ttt512_bs4_lr2e5
ttt512_bs4_lr2e5_lossstop
wide32_baseline_ttt256
baseline_ttt256_accstop
baseline_ttt256_lr2e5
baseline_ttt256_bs4_lr5e5
baseline_ttt256_input3072
baseline_ttt256_bs4_input3072
wide32_ttt512_bs4_lr2e5
```

## Original Optimization Plan

This was the pre-sweep plan used to generate the local diagnostic runs. The
completed results below supersede the candidate settings in this section.

### Phase 1: Five-Output Diagnostic Sweep

Run these on the primary five-output set. Keep every report and compare exact
top1/top2/top-max plus pixel@2, not just runtime.

| Case | Purpose | Main differences |
| --- | --- | --- |
| `baseline_current` | anchor to latest submission | chunk 50, TTT256, train batch 8, LR 5e-5, v6/b4, pool16/scoring16 |
| `chunk49_current` | checkpoint choice | same settings, chunk 49 |
| `ttt512_bs4_lr5e5` | recover update count | TTT512, train batch 4, LR 5e-5 |
| `ttt512_bs4_lr2e5` | test lower LR with more updates | TTT512, train batch 4, LR 2e-5 |
| `ttt512_bs4_lr2e5_lossstop` | early-stop guard | same as above, loss plateau stop after warmup |
| `wide32_ttt512_bs4_lr2e5` | candidate/rerank breadth | v8/b4, pool32/scoring32, TTT512, train batch 4, LR 2e-5 |

Interpretation:

- If `chunk49_current` beats `baseline_current`, checkpoint selection is higher
  leverage than runtime scaling.
- If TTT512 + batch4 improves exact or top-max without hurting pixel@2, the
  current batch8 profile is under-adapting.
- If `wide32` improves top2 from existing top-max candidates, the submission
  should spend the extra 6 hours on candidate breadth and scoring.
- If early stopping preserves exact results and cuts easy items, enable it only
  with the deeper TTT profile. Do not use an `accuracy_pct` target alone as the
  primary stop criterion; support-set token accuracy can look high before exact
  output quality is stable.

### Phase 2: Hard11 Or Holdout30 Confirmation

After the five-output screen, run the top two settings on a broader set:

1. Hard11 if we need quick Kaggle-like stress.
2. Holdout30 if time permits.

Do not submit based only on the five-output set. It is a high-signal tuning set,
not a representative score estimate.

### Phase 3: Submission Candidate

If the five-output and broader confirmation agree, the first 12-hour candidate
should be one of:

```text
Conservative:
chunk 49 or 50, TTT512, train batch 4, GA1, LR 2e-5 or 5e-5,
views 6, beam 4, pool16/scoring16, scoring D4, eval batch 20.
```

```text
Aggressive:
chunk 49 or 50, TTT512, train batch 4, GA1, LR 2e-5,
views 8, beam 4, pool32/scoring32, scoring D4, scoring batch 16, eval batch 20.
```

The aggressive profile is the better use of a 12-hour L4x4 window if it remains
within budget, because the recent evals have many cases where pixel accuracy and
top-max are stronger than top2.

## Five-Output Sweep Results

Completed local diagnostic sweep, 2026-06-29. These runs use the five-output
set above and should be interpreted as high-signal local diagnostics, not as
public-score estimates.

| Case | Dur(s) | Top-1 | Top-2 | Top-max | Items @2/@max | Pixel@2 | Avg correct pos | Top-2 IDs | Top-max IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `baseline_current` | 790.8 | 0.333 | 0.778 | 0.778 | 2/2 | 0.951 | 1.67 | `7666fa5d,7b0280bc` | `7666fa5d,7b0280bc` |
| `chunk49_current` | 792.0 | 0.667 | 0.667 | 0.667 | 2/2 | 0.939 | 1.00 | `7666fa5d,7b0280bc` | `7666fa5d,7b0280bc` |
| `ttt512_bs4_lr5e5` | 954.9 | 0.444 | 0.444 | 0.556 | 1/1 | 0.932 | 4.00 | `7666fa5d` | `7666fa5d` |
| `ttt512_bs4_lr2e5` | 987.2 | 0.000 | 0.000 | 0.667 | 0/2 | 0.903 | 8.50 | - | `7666fa5d,7b0280bc` |
| `wide32_baseline_ttt256` | 849.3 | 0.333 | 0.444 | 0.778 | 1/2 | 0.912 | 2.67 | `7666fa5d` | `7666fa5d,7b0280bc` |
| `baseline_ttt256_accstop` | 725.8 | 0.000 | 0.444 | 0.778 | 1/2 | 0.905 | 3.00 | `7666fa5d` | `7666fa5d,7b0280bc` |
| `baseline_ttt256_lr2e5` | 827.1 | 0.000 | 0.000 | 0.000 | 0/0 | 0.911 | - | - | - |
| `baseline_ttt256_bs4_lr5e5` | 811.6 | 0.333 | 0.778 | 0.889 | 2/2 | 0.948 | 5.00 | `7666fa5d,7b0280bc` | `7666fa5d,7b0280bc` |
| `baseline_ttt256_input3072` | 798.4 | 0.000 | 0.778 | 0.778 | 2/2 | 0.951 | 2.00 | `7666fa5d,7b0280bc` | `7666fa5d,7b0280bc` |
| `baseline_ttt256_bs4_input3072` | 832.9 | 0.333 | 0.333 | 0.778 | 1/2 | 0.894 | 2.33 | `7666fa5d` | `7666fa5d,7b0280bc` |
| `baseline_self2_current` | 1409.2 | 0.333 | 0.778 | 0.778 | 2/2 | 0.941 | 1.67 | `7666fa5d,7b0280bc` | `7666fa5d,7b0280bc` |

Read:

- Chunk 50 remains the better submission checkpoint for this diagnostic.
  Chunk 49 has higher top-1 on these items, but lower challenge-weighted top-2
  and lower pixel@2.
- The current 2048-token baseline is still the cleanest exact-ranking default:
  tied best top-2, best pixel@2, and better correct-answer position than the
  batch4 variant.
- `baseline_ttt256_bs4_lr5e5` is the only setting that improves top-max
  (`0.889` vs `0.778`) while preserving top-2. It did not improve top-2, and
  its average correct position is much worse (`5.00`), so it is a candidate
  diversity/reranking lead, not a clean submission default.
- Global TTT512 is rejected for now. Both LR variants hurt top-2; LR 2e-5 found
  correct grids only deep in the pool and ranked them badly.
- Candidate/scoring width 32 is rejected as a global setting in its current
  form. It preserved top-max but lost top-2, which is exactly the wrong trade
  for submission scoring.
- Early stopping with an `accuracy_pct=99.9` target is too aggressive. It saved
  runtime but dropped top-2 from `0.778` to `0.444`.
- Expanding prompt length to 3072 is not a global win. Batch8+3072 preserved
  top-2 and pixel@2 but lost top-1/top-max. Batch4+3072 badly hurt top-2 and
  pixel@2. Longer context may still be useful as a targeted policy for tasks
  that are demonstrably cropped at 2048, but not as a default.
- Two self-ensemble runs doubled selected predictions and increased the average
  top-max candidate count (`14.0` after run 1 to `23.3` after run 2), but did
  not improve top-2, top-max, or solved IDs on this diagnostic. The second run
  is not a useful standalone submission default without a candidate-pool
  reranker.

## Speed Follow-Up, 2026-06-30

The 2026-06-30 follow-up targeted the active speed goal directly: at least 20%
faster Giotto model time on the same primary five-output diagnostic set without
losing the baseline Top-2 exact solved set. The baseline comparison uses the
2026-06-29 `baseline_current` run: `636.7s` progress-table model time,
`790.8s` JSON report duration, and Top-2 solved IDs
`7666fa5d,7b0280bc`.

| Case | Model time | Speed vs baseline | Report duration | Top-1 | Top-2 | Pixel@2 | Top-2 IDs | Read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `scoring_identity_current` | `594.6s` | `+6.6%` | `773.1s` | `0.000` | `0.778` | `0.941` | `7666fa5d,7b0280bc` | Safe for Top-2, not enough speed alone |
| `ttt128_current` | `515.3s` | `+19.1%` | `685.0s` | `0.000` | `0.333` | `0.912` | `7666fa5d` | Too aggressive; loses a solved task |
| `ttt192_scoring_identity` repeat 1 | `491.9s` | `+22.7%` | `649.7s` | `0.000` | `0.667` | `0.962` | `7666fa5d,7b0280bc` | Clears model-time speed target and preserves Top-2 set |
| `ttt192_scoring_identity` repeat 2 | `494.3s` | `+22.4%` | `652.7s` | `0.667` | `0.667` | `0.955` | `7666fa5d,7b0280bc` | Repeat confirms Top-2 set and speed; ranking varied positively |

The Top-2 scalar differs from the older weighted JSON value because the local
scorer reports both challenge-weighted and model-output-only views; the
decision criterion here is the exact Top-2 solved challenge set on the
diagnostic (`7666fa5d` and `7b0280bc`) plus the progress-table model time.

Recommended speed override for the next broader confirmation run:

```text
T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=192
T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=false
```

Keep the rest of the latest successful submission settings unchanged. This is
now the best local speed candidate: two independent repeats cleared the 20%
model-time target and kept the same Top-2 exact solved challenge IDs. The
T5Gemma2 submission notebook generator has been updated to use this speed
profile by default, but it should still be confirmed on a broader set before
treating it as a representative score estimate, because the evidence is
intentionally a high-signal three-parent-task diagnostic.

## Current Recommendation

Use a two-tier recommendation:

1. Accuracy baseline: keep the latest successful submission settings unchanged.
2. Speed candidate: apply the two-setting override above when the goal is to
   cut Giotto runtime while preserving the observed Top-2 exact set.

Baseline settings:

```text
chunk_0050
T5GEMMA2_1B_MAX_INPUT_LENGTH=2048
T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH=2048
T5GEMMA2_1B_SAFE_UNIFORM_CROP=1
T5GEMMA2_1B_GIOTTO_SAFE_UNIFORM_CROP=1
T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS=6
T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE=4
T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K=16
T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT=16
T5GEMMA2_1B_GIOTTO_SCORING_USE_D4=true
T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS=6
T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS=4
T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS=256
T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4=true
T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE=8
T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS=1
T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE=20
```

The next productive optimization is not more global compute. It is targeted
reranking/selection work:

1. Compare diagnostics for baseline vs `baseline_ttt256_bs4_lr5e5` on the hard
   `b6f77b65` outputs and inspect where the extra correct top-max candidate is
   ranked.
2. Add a policy-grid or reranker feature that can promote correct deep
   candidates without widening every task's top-2 noise.
3. Only then reconsider batch4 or wider pools as a submission setting.

If we need one additional Kaggle run before reranking work, use the current
baseline again as the variation baseline. The sweep does not support switching
global defaults to TTT512, candidate width 32, LR 2e-5, early-stop target 99.9,
3072 prompt length, or two self-ensemble runs without a reranker.

Implementation note, 2026-06-29: the Giotto wrapper now exposes
`T5GEMMA2_1B_GIOTTO_SELF_ENSEMBLE_RUNS`. Self-ensemble runs also need
per-run sidecars for posthoc policy grids; the pipeline now writes self-ensemble
diagnostics under `artifacts/giotto_diagnostics/<run_id>/run_N`, and
`scripts/analyze_giotto_sidecar_reranker.py` recursively merges repeated task
keys into one candidate pool.
