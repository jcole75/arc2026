# NVARC Qwen-4B ARC-1.5 learning-rate and augmentation sweep

Status: complete development result

Date: 2026-09-19

## Question

For the NVARC Qwen-4B step-93000 notebook, do three training augmentation
passes improve throughput over the submission's four passes, and does changing
the TTT learning rate improve official-equivalent top-2 accuracy or correct
outputs per hour?

## Protocol

- Model: `nvarc-qwen3-4b-step93000-kaggle`
- Hardware: one local RTX 3090
- Development panel: ARC-1.5 `eval_set_100_hard`, `task_51` through `task_60`
- Ten tasks and ten test outputs
- Fixed inference augmentation count: 16
- Fixed rescore augmentation count: 8
- Fixed selection: `score_kgmon`, rescoring mode `both`
- Training passes: 3 or 4, producing 24 or 32 training examples per task
- Learning rates: `2.5e-5`, `5e-5`, and `1e-4`
- Test labels were unavailable to the worker. Saved predictions were scored
  host-side after inference.
- ARC-2 holdout30 was not used for selection.

Pixel accuracy below is micro-averaged over all 4,511 target pixels. A
wrong-sized or absent grid receives zero correct pixels. "Best-of-2 pixel"
uses the more pixel-accurate of the two saved attempts for each test output;
it is diagnostic and is not the official ARC exact-match metric.

## Results

| Training passes | Training examples/task | Learning rate | Top-1 exact | Official-equivalent top-2 exact | Wall time | Top-2 outputs/hour | Top-1 pixel | Best-of-2 pixel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 24 | `2.5e-5` | 8/10 | 8/10 | 41.3 min | 11.62 | 85.92% | 85.92% |
| 3 | 24 | `5e-5` | 7/10 | 8/10 | 45.9 min | 10.46 | 90.40% | 90.67% |
| 3 | 24 | `1e-4` | 7/10 | 8/10 | 38.1 min | **12.59** | 94.57% | 94.97% |
| 4 | 32 | `2.5e-5` | **9/10** | **9/10** | 46.5 min | 11.60 | **99.96%** | **99.96%** |
| 4 | 32 | `5e-5` | 8/10 | **9/10** | 46.2 min | **11.69** | 91.18% | 91.58% |
| 4 | 32 | `1e-4` | 7/10 | 8/10 | 48.6 min | 9.88 | 79.89% | 81.98% |

The adjacent augmentation sweep also measured one, two, and eight passes at
`5e-5`:

| Training passes | Training examples/task | Top-2 exact | Wall time | Top-2 outputs/hour | Best-of-2 pixel |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 4/10 | 24.4 min | 9.85 | 56.79% |
| 2 | 16 | 8/10 | 38.7 min | 12.39 | 90.47% |
| 4 | 32 | 9/10 | 46.6 min | 11.59 | 91.58% |
| 8 | 64 | 8/10 | 66.3 min | 7.24 | 99.56% |

## Task-level finding

The two four-pass settings at `2.5e-5` and `5e-5` solve the same nine tasks.
At `5e-5`, `task_57` has no valid decoded grid and therefore contributes
0/380 pixels. At `2.5e-5`, attempt 1 is correctly shaped and matches 378/380
pixels; attempt 2 matches 376/380. Across the full panel, the `2.5e-5` top-1
submission matches 4,509/4,511 pixels.

This makes four passes at `2.5e-5` the development winner. It does not yet
establish a general improvement: the exact top-2 score is tied, the finding is
driven by one task, and the same ten tasks were used throughout the sweep.

## Decision and next experiment

Keep four training passes. Reject one, two, three, and eight passes as the
primary submission setting on the present evidence. Reject `1e-4` at four
passes.

Promote `2.5e-5` against the current `5e-5` setting in a prospective matched
comparison on a disjoint ARC-1.5 hard panel before changing the submission.
Use at least 20 tasks, identical task order and budgets, and report:

- official-equivalent top-1 and top-2 exact outputs;
- correct top-2 outputs per full wall-clock hour;
- top-1 and diagnostic best-of-2 pixel accuracy;
- valid-shape and missing-output rates;
- per-task paired wins, losses, and ties.

If `2.5e-5` retains exact accuracy and removes invalid outputs, confirm it once
on the sealed ARC-2 holdout. Further learning-rate interpolation on this dev10
panel should wait; the panel is nearly saturated and additional tuning would
mostly increase selection bias.

## Artifacts

- Full LR/pass sweep: `/media/jcole75/8T/arc2026-runs/nvarc93k_arc15_dev10_lr_passes_sweep_20260919`
- Initial augmentation sweep: `/media/jcole75/8T/arc2026-runs/nvarc93k_arc15_dev10_sweep_20260919`
- One-pass follow-up: `/media/jcole75/8T/arc2026-runs/nvarc93k_arc15_dev10_train8_followup_20260919`

The first LR-sweep launch and one later GPU-contention launch failed before
producing comparable results. Their logs are archived under the LR sweep root
and are excluded from the table.
