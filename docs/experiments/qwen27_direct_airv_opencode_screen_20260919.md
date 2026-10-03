# Qwen-27B direct/AIRV signals for OpenCode task triage

## Decision

The historical data contains a real but unconfirmed ranking signal. On the 12-task overlap with two matched modern OpenCode seeds, historical query-output pixel accuracy has an AUC of 0.719. A 5% cutoff selected 5 tasks: 5/10 seed-exposures solved, versus 2/14 below the cutoff. Task-level Fisher p=0.152; this is exploratory, not a validated scheduler.

The pixel feature is **host-only and illegal at competition time** because it uses the unknown query answer. It is useful only as a mechanism test. The AIRV agreement features available without labels did not reproduce a strong signal here. The next test should use leave-one-training-pair-out direct predictions and score them only against the known training output, then validate the frozen cutoff on task-disjoint OpenCode runs while charging screening time.

## Matched ARC-2 result

| Signal (higher is predicted easier) | AUC for solve in either seed | Exact one-sided p |
|---|---:|---:|
| `oracle_weighted_pixel_accuracy` | 0.719 | 0.141 |
| `oracle_min_query_pixel_accuracy` | 0.516 | 0.487 |
| `oracle_max_query_pixel_accuracy` | 0.750 | 0.107 |
| `label_free_mean_max_vote_share` | 0.562 | 0.406 |
| `label_free_mean_shape_consensus` | 0.562 | 0.406 |
| `label_free_mean_valid_view_fraction` | 0.250 | 1.000 |
| `label_free_negative_mean_unique_candidates` | 0.656 | 0.236 |

| Oracle pixel cutoff | Selected tasks | Either-seed solves | Seed-exposure solves | Completed exposures | Rejected exposure solves | Fisher p |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0% | 12 | 4/12 | 7/24 (29.2%) | 12/24 | 0/0 | n/a |
| 1.0% | 8 | 3/8 | 5/16 (31.2%) | 10/16 | 2/8 | 0.593939393939394 |
| 2.5% | 6 | 3/6 | 5/12 (41.7%) | 8/12 | 2/12 | 0.2727272727272727 |
| 5.0% | 5 | 3/5 | 5/10 (50.0%) | 8/10 | 2/14 | 0.15151515151515152 |
| 10.0% | 3 | 2/3 | 3/6 (50.0%) | 6/6 | 4/18 | 0.23636363636363636 |
| 25.0% | 3 | 2/3 | 3/6 (50.0%) | 6/6 | 4/18 | 0.23636363636363636 |
| 50.0% | 1 | 1/1 | 1/2 (50.0%) | 2/2 | 6/22 | 0.3333333333333333 |

### Task table

| Task | Oracle pixel | AIRV vote share | AIRV shape consensus | Solved seeds | Completed seeds |
|---|---:|---:|---:|---:|---:|
| `16de56c4` | 0.516 | 0.333 | 0.333 | 1/2 | 2/2 |
| `d35bdbdc` | 0.373 | 0.444 | 0.444 | 0/2 | 2/2 |
| `221dfab4` | 0.334 | 0.333 | 0.333 | 2/2 | 2/2 |
| `581f7754` | 0.077 | 0.333 | 0.333 | 0/2 | 0/2 |
| `247ef758` | 0.062 | 0.417 | 0.417 | 2/2 | 2/2 |
| `b6f77b65` | 0.028 | 0.333 | 0.333 | 0/2 | 0/2 |
| `78332cb0` | 0.022 | 0.333 | 0.333 | 0/2 | 2/2 |
| `446ef5d2` | 0.015 | 0.333 | 0.333 | 0/2 | 0/2 |
| `4a21e3da` | 0.004 | 0.333 | 0.333 | 0/2 | 0/2 |
| `62593bfd` | 0.003 | 0.417 | 0.417 | 2/2 | 2/2 |
| `36a08778` | 0.001 | 0.500 | 0.500 | 0/2 | 0/2 |
| `2d0172a1` | 0.000 | 0.333 | 0.333 | 0/2 | 0/2 |

## ARC-1.5 cross-era replication

This smaller check predicts the later 6/10 native code-harness result from earlier direct/AIRV pixel scores. It is also exploratory and uses query labels.

| Historical screen | Seconds/task | Pixel AUC | Exact one-sided p |
|---|---:|---:|---:|
| `arc15_hard10_qwen38_27b.items.json` | 69.0 | 0.667 | 0.233 |
| `arc15_hard10_qwen38_27b_low_budget1536.items.json` | 48.9 | 0.542 | 0.457 |
| `arc15_hard10_qwen38_27b_medium_budget8192.items.json` | 157.3 | 0.750 | 0.129 |
| `arc15_hard10_qwen38_27b_xhigh_compact_budget16384.items.json` | 340.3 | 0.375 | 0.762 |
| `arc15_hard10_qwen38_27b_xhigh_tools_airv4.items.json` | 2043.3 | 0.562 | 0.400 |

## Recommended prospective test

1. Build a cheap leave-one-training-pair-out screen: hide one known training output, ask the 27B model for a direct output from the remaining pairs, and compute pixel and shape accuracy against the held-out training output.
2. Add zero-label features: agreement across two short samples, predicted-shape agreement, parse validity, time-to-first-grid, and visible task size/query count.
3. Fit on development tasks only. Freeze the feature transform, cutoff, task ordering, screen budget, and fallback exploration quota before a task-disjoint confirmation run.
4. Compare full-clock correct outputs/hour against the current multi-test-first policy. Charge model startup and every screening token. Promote only if the confidence interval supports a net gain; retain some exploration so low-screen tasks such as `62593bfd` are not permanently discarded.

## Provenance and limits

- The matched ARC-2 comparison uses exactly two frozen one-hour OpenCode runs and 12 overlapping tasks. Unfinished tasks count as failures for the one-hour scheduling goal.
- Repeated seed exposures are shown descriptively; the Fisher test is task-level.
- The cutoff table is exploratory and was inspected after outcomes. It is not an unbiased estimate of future performance.
- Full nested AIRV took about six wall-clock hours for 30 tasks at concurrency eight, so it is far too expensive to serve as the screen itself.
