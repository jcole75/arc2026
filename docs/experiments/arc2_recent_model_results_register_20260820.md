# ARC-AGI-2 recent model results register

**Report date:** 2026-08-20
**Scope:** the Qwen 27B, W1280, LongT5+DRM, and W2048 experiments discussed
and executed in the 2026-08-19 to 2026-08-20 experiment cycle. This is not a
catalog of every historical run in the repository.

## Executive summary

- The strongest reproducible DRM result in the new deterministic two-group
  comparison is **W1280 step 1.8M**: 7/50 top-two query hits, 4/30 completely
  solved tasks, and an official ARC task-macro top-two score of **14.44%**.
  W1280 step 1.6M and LongT5+DRM step 1.65M each reached 6/50 top-two queries
  and 2/30 completely solved tasks. LongT5 was about 54% slower than W1280.
- The full Qwen3.8-27B GGUF Nested-AIRV3 run on holdout30 reached 3/50 exact
  queries, 1/30 completely solved tasks, and **6.67% official ARC task-macro**.
  Its raw 8.55% cell metric is not directly comparable to the DRM dense metric.
- On the separate ARC15 hard10 suite, the same Qwen3.8-27B model peaked at
  **7/10 top one and 8/10 top two** with AIRV4. Reducing to identity plus rot90
  retained 7/10 but did not recover AIRV4's eighth top-two solve.
- Label-free ensembling of the strongest hard10 runs retained 8/10 top two.
  Their gold-aware candidate-union oracle was 9/10; this is a diagnostic upper
  bound, not a deployable score.
- Qwen3.5-27B LoRA SFT improved task-disjoint public development exactness from
  7/157 base queries to 16/157 at rank 16 and 20/157 at rank 32. Both adapters
  remained **0/50 exact on locked holdout30**, so the dev gain did not transfer.
- The requested W2048 ordinary-continuation step 2.05M evaluation is running
  locally under the corrected deterministic two-group protocol. The immutable
  W2048 step 1.6M checkpoint is the queued control. No result is claimed for
  either arm until its completion artifact exists.

## Metric definitions and comparison boundaries

- **Query exact** counts exact output grids. **Completely solved task** requires
  every test query for a parent task to be exact.
- **Official ARC task-macro** gives each parent task one point divided equally
  over its test queries, then averages over the 30 tasks. It can therefore be
  higher or lower than query-micro accuracy.
- **Top two** means either saved submission attempt is exact. Qwen SFT used one
  greedy candidate, so it has no independent top-two result.
- DRM **dense cell accuracy** is the mean best shape-aligned candidate accuracy
  over queries, with a wrong shape scored as zero. Qwen's saved **cell
  accuracy** uses a different raw evaluator. Cell percentages are comparable
  within a family/protocol, not across the DRM and Qwen tables.
- ARC15 hard10 and ARC2 holdout30 are different task suites. A score on one is
  not an estimate of performance on the other.
- All scores here are local or GH200 evaluations. None is a Kaggle competition
  score.

## 1. Deterministic DRM holdout30 comparison

All three completed rows use the same frozen materialized tensors, strict
deterministic Flash SDPA, two independent 15-task cohorts, 3,500 full-weight
TTT optimizer updates per cohort, Adam-Atan2, batch 12, 500 warmup updates,
EMA 0.999, AIRV-8, and evaluation batch 32.

| Checkpoint | Query exact p1 / p2 | Completely solved tasks p1 / p2 | Official task-macro p1 / p2 | Dense cell | Shape coverage | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1280 1.6M | 5/50 / 6/50 | 2/30 / 2/30 | 9.44% / 10.56% | **80.15%** | **88%** | 1.40 h |
| **W1280 1.8M second epoch** | **5/50 / 7/50** | **2/30 / 4/30** | **9.44% / 14.44%** | 77.33% | 86% | **1.39 h** |
| LongT5+DRM 1.65M | 5/50 / 6/50 | 2/30 / 2/30 | 10.00% / 11.11% | 79.73% | **88%** | 2.16 h |

Interpretation:

- W1280 1.8M improved top-two exact coverage over the deterministic 1.6M
  control, but lost 2.82 percentage points of dense accuracy. It is the exact
  winner, not a uniform winner.
- LongT5+DRM matched W1280 1.6M's exact query/task counts, scored 0.42 points
  lower on dense accuracy, and took roughly 54% longer.
- The earlier stochastic W1280 1.6M observation reached 8/50 top two and 2/30
  completely solved tasks, with 74.57% dense accuracy and 2.06 h runtime. It
  did not reproduce after the deterministic-training defect was isolated and
  is retained only as a historical stochastic observation, not the control.

Authoritative report:

```text
/home/jcole75/arc2026/drm/DenoisingRecursionModels/docs/w1280_holdout30_repeat_diagnosis_20260820.md
```

Run roots:

```text
/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_frozen_g15x3500_holdout30_deterministic_20260820
/media/jcole75/8T/arc2026-runs/drm_w1280_step1800k_frozen_g15x3500_holdout30_deterministic_20260820
/media/jcole75/8T/arc2026-runs/drm_w1280_longt5_step1650k_frozen_g15x3500_holdout30_deterministic_20260820
```

## 2. Qwen3.8-27B GGUF results

Model: `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL`.

### Full ARC2 holdout30 Nested-AIRV3 on GH200

Configuration: xhigh reasoning, 16,384-token reasoning budget, 24,576 maximum
tokens, Python/ARC tools, 12 tool rounds, eight parallel workers, and outer
views `identity`, `rot90`, and `rot180`. This is inference-time AIRV/tool use;
the model was not fine-tuned in this run.

| Metric | Result |
| --- | ---: |
| Tasks / queries | 30 / 50 |
| Query exact top one / top two | 3/50 / 3/50 |
| Completely solved tasks top one / top two | 1/30 / 1/30 |
| Official ARC task-macro top one / top two | **6.67% / 6.67%** |
| Raw cell accuracy | 1,637/19,142 = 8.55% |
| Shape match | 5/50 = 10.00% |
| Runtime | 21,846.83 s = 6.07 h |
| Completion tokens / throughput | 5,814,313 / 33.84 tokens/s |

The exact grids were one query each from `16de56c4`, `53fb4810`, and
`dd6b8c4b`. Only `53fb4810` was a completely solved parent task. Because the
other two tasks each have two test queries, official task-macro credit is
0.5 + 1.0 + 0.5 = 2.0 task-equivalents, or 2/30 = 6.67%.

Artifacts:

```text
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_27b_arc2_holdout30_nested_airv3.json
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_27b_arc2_holdout30_nested_airv3.items.json
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_27b_arc2_holdout30_nested_airv3_gh200.html
```

### Stateful-REPL forced-retry fast10 follow-up

The ten-task fast suite contains the three tasks with exact queries in the
full run plus seven closest misses. It has 20 queries and is holdout-selected,
so it is useful for iteration but is not an independent benchmark.

| Metric | Full-run artifact filtered to fast10 | Stateful REPL, forced retries = 2 |
| --- | ---: | ---: |
| Completely solved tasks | 1/10 | **2/10** |
| Query exact | **3/20** | 2/20 |
| Raw cell accuracy | 25.89% | **31.28%** |
| Shape match | **5/20** | 4/20 |
| Sum of per-query durations | 68,820.00 s | 82,306.81 s |
| Mean per-query duration | 57.4 min | 68.6 min |

The stateful run gained the completely solved task `8f215267` and 5.39 cell
points, but lost query-level exactness on parts of `16de56c4` and `dd6b8c4b`.
Its average query compute time was about 19.6% higher. Forced retries occur
only after an observed verification or Python failure; they do not retry every
wrong final answer.

### ARC15 hard10 inference sweep

This is a separate ten-task, one-query-per-task suite. The table is generated
from the retained `*.items.json` artifacts.

| Run | Top one | Top two | Raw cell | Shape | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline medium, max 4,096 | 0/10 | 0/10 | 1.00% | 1/10 | 0.19 h |
| Low budget 1,536 | 0/10 | 0/10 | 69.16% | 5/10 | 0.14 h |
| Medium budget 8,192 | 0/10 | 0/10 | **81.26%** | **9/10** | 0.44 h |
| Compact xhigh 16,384 | 1/10 | 1/10 | 75.13% | 7/10 | 0.95 h |
| xhigh tools, eight rounds | 3/10 | 3/10 | 23.52% | 3/10 | 1.94 h |
| Standard model-AIRV prompt | 6/10 | 6/10 | 57.03% | 7/10 | 1.65 h |
| Model-driven AIRV | 7/10 | 7/10 | 57.55% | 7/10 | 1.54 h |
| Adaptive V3 persistent inspection | 7/10 | 7/10 | 75.32% | **9/10** | 2.91 h |
| AIRV2 identity + rot90 | 7/10 | 7/10 | 75.61% | 8/10 | 2.66 h |
| **AIRV4 identity + rotations** | **7/10** | **8/10** | 76.87% | **9/10** | 5.68 h |

The medium-budget result is the clearest warning against selecting on dense
or shape metrics: it had the best raw cell score and 9/10 correct shapes, but
zero exact outputs.

The older `qwen38_27b_airv_and_tools_benchmarks.md` note reports a 2/10
zero-shot result, but no retained matched artifact supports that row. The
authoritative saved baseline artifact is 0/10 and is the value used here.

### Hard10 ensemble result

| Sources | Label-free top one | Label-free top two | Gold-aware oracle union | Selected top-one cell | Oracle-best cell | Component time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIRV4 + V3 + model-AIRV | **8/10** | **8/10** | **9/10** | 71.42% | 77.94% | 10.13 h |

The sweep evaluated all 511 non-empty combinations of the nine complete runs.
No label-free combination exceeded 8/10 top two. The 9/10 oracle only says a
correct grid appeared somewhere in the union; it uses gold labels and is not
a deployable selector.

Qwen3.8 detail report:

```text
/home/jcole75/arc2026/docs/experiments/qwen38_27b_results_register_20260819.md
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_arc15_ensemble_analysis.json
```

## 3. Qwen3.5-27B LoRA/SFT on GH200

This is a different model/checkpoint and protocol from the Qwen3.8 GGUF tool
runs above. It uses BF16 frozen base weights plus LoRA, one greedy identity
generation per query, and no TTT, AIRV, Python tools, REPL, verifier, or forced
retry.

Data and dose:

- The 1,000 ARC2 training tasks were split by whole task ID into 850 train and
  150 development tasks with seed 20260819.
- The 90 ARC2 evaluation tasks outside holdout30 were additional training data.
- Holdout30 was excluded from training and used only for final reporting.
- Training used eight dihedral views, 64 optimizer updates, microbatch 1,
  gradient accumulation 8, learning rate 1e-5, and max length 8,192.
- Development task `05a7bcf2` exceeded the token limit after SFT, leaving 149
  post-SFT tasks and 157 queries for rank-arm evaluation.

### Task-disjoint development results

| Model | Exact queries | Exact tasks | Parsed | Shape | Raw cell | Eval runtime | Train runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen base aggregate | 7/157 | 7/150 | — | — | — | — | — |
| LoRA rank 16, alpha 32 | 16/157 | 14/149 | 153/157 | 130/157 | **71.94%** | 2.32 h | 1.23 h |
| **LoRA rank 32, alpha 64** | **20/157** | **18/149** | 147/157 | 130/157 | 68.93% | 2.51 h | 1.26 h |

Rank 32 gained four exact queries and four exact tasks over rank 16, but lost
3.01 cell points and parsed six fewer responses. Paired exact-query
transitions were two rank-16-only, 14 shared, and six rank-32-only.

### Locked holdout30 results

| Model | Exact queries | Completely solved tasks | Parsed | Shape | Raw cell | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 0/50 | 0/30 | — | — | — | — |
| LoRA rank 16 | **0/50** | **0/30** | 47/50 | 39/50 | **70.34%** | 1.18 h |
| LoRA rank 32 | **0/50** | **0/30** | 46/50 | 38/50 | 66.16% | 1.14 h |

The bounded SFT pilot improved task-disjoint development exactness but did not
produce one exact holdout output. Rank 32 changed 26/50 holdout predictions
relative to rank 16 without making any exact. This is evidence against
promoting either adapter on the basis of this dose.

Run roots:

```text
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/arc2_train_plus_eval90_sft_lora_r16_u64_recovery_20260820
/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/runs/arc2_train_plus_eval90_sft_lora_r32_u64_recovery_20260820
```

## 4. W2048 checkpoint evaluations

### Completed historical logical-batch protocol

These two local evaluations used the older full-suite protocol: logical
optimizer batch 32 implemented as microbatch 8 with gradient accumulation 4,
3,500 updates, 112,000 nominal TTT examples, Adam-Atan2, LR 6e-5 to 6e-6,
warmup 500, weight decay 0.1, EMA 0.999, and AIRV-32. They predate the new
strict deterministic two-group comparison and should not be mixed with it.

| W2048 checkpoint | Query exact p1 / p2 | Official p1 / p2 / p5 / p10 / p32 | Dense cell | LM loss |
| --- | ---: | ---: | ---: | ---: |
| **1.8M** | **8/50 / 8/50** | **13.89 / 13.89** / 15.56 / 15.56 / 15.56% | **85.24%** | **0.9875** |
| 2.0M | 6/50 / 7/50 | 11.11 / 12.78 / 14.44 / **18.89 / 18.89%** | 84.95% | 1.0080 |

The 1.8M checkpoint was better at top rank and dense accuracy. The 2.0M
checkpoint had broader deep candidate coverage, so calling it simply
"regressed" depends on whether the target is top two or deep oracle coverage.

Artifacts:

```text
/media/jcole75/8T/arc2026-runs/drm_w2048_step1800k_logical32_ga4_b8_replicate17p78_local_20260815/summary.json
/media/jcole75/8T/arc2026-runs/drm_w2048_step2000k_logical32_ga4_b8_best_local_20260815/summary.json
```

### Current deterministic 2.05M versus original 1.6M comparison

The longer ordinary continuation's last durable checkpoint is step 2.05M.
Although training reached approximately step 2.070M before it was paused, no
later durable checkpoint exists. Its matched local evaluation is running
first; the original W2048 step 1.6M checkpoint is queued immediately after it.

Both arms use frozen materialized TTT/AIRV tensors, strict deterministic Flash
SDPA, two independent 15-task cohorts, 3,500 TTT updates per cohort, batch 12,
warmup 500, Adam-Atan2, EMA 0.999, AIRV-8, and evaluation batch 32. This is a
new matched checkpoint comparison, not a replay of the older logical-32
AIRV-32 table.

| Arm | Checkpoint SHA-256 | Status |
| --- | --- | --- |
| Ordinary continuation 2.05M | `a76674c643700f7a1cca63aa79af9a3db18239c69ea59840d56eda762350c232` | Running locally; no score yet |
| Original 1.6M control | `760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81` | Queued after 2.05M; no score yet |

Checkpoints and run roots:

```text
/media/jcole75/8T/arc2026-models/drm/w2048_standard_continuation_step2050k_20260820/step_2050000
/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt
/media/jcole75/8T/arc2026-runs/drm_w2048_standard_continuation_step2050k_frozen_g15x3500_holdout30_20260820
/media/jcole75/8T/arc2026-runs/drm_w2048_step1600k_frozen_g15x3500_holdout30_control_20260820
```

## 5. Evidence policy

- The deterministic W1280/LongT5 table is the current checkpoint-comparison
  baseline. The stochastic 8/50 W1280 run is an observation, not a baseline.
- One fixed 30-task holdout is noisy. Exact pass, dense accuracy, and runtime
  should be reported separately; none should be inferred from another.
- The hard10 suite was used repeatedly to tune prompts and view choices. Its
  results measure iterative engineering progress on those ten tasks, not
  independent generalization.
- Oracle candidate-union scores and gold-aware best-cell metrics are explicitly
  label-informed diagnostics.
- Pending W2048 arms remain pending until root `COMPLETE`, score report, clean
  submission audit, and final metrics all exist.
