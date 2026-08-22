# Qwen3.8-27B ARC results register

**Report date:** 2026-08-20 (local time; remote artifacts may be timestamped in UTC)
**Model:** `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL`
**Purpose:** Consolidated record of the ARC15 hard10 experiments, candidate
ensembling analysis, and GH200 ARC2 holdout runs discussed in this experiment
cycle.

## Executive summary

- The strongest completed ARC15 hard10 run is AIRV4: **8/10 top-2 exact**,
  with **7/10 top-1 exact**, 76.87% saved cell accuracy, and 5.68 h elapsed.
- A sweep of all **511 non-empty combinations** of the nine complete ARC15
  runs did not improve top-2 exactness beyond 8/10.
- AIRV4 + V3 (or AIRV4 + model-AIRV) has a **9/10 candidate-union oracle**,
  but the label-free selector remains at 8/10. The missing task is `task_21`,
  which has no correct candidate in the union.
- The completed GH200 full 30-task Nested-AIRV run scored **1/30 tasks** and
  **3/50 queries**. On the same 10-task subset used by the stateful follow-up,
  the original run scored 1/10 tasks while the stateful run scored 2/10.
- The stateful GH200 run improved matched-subset cell accuracy from 25.89% to
  31.28%, but its average query time was about 19.6% higher.
- The identity+rot90 AIRV2 ablation completed at **7/10**, 75.61% saved cell
  accuracy, and 2.66 h. It matched the 7/10 top-one result from AIRV4 but did
  not recover AIRV4's eighth top-two solve.

## Metric and provenance rules

### Exactness

- **Query exact** is an exact match for one test query.
- **Task exact** requires every query belonging to that task to be exact.
- On ARC15 hard10 there is one query per task, so task and query exactness
  coincide for the complete runs.
- **Top-2** means at least one of the two saved candidates is exact. **Top-1**
  means the first candidate is exact.

### Cell accuracy caveat

The saved evaluator's `pred` field selects the correct candidate when the
gold grid is present, so its `cell_accuracy` is a useful best-of-saved-
candidates diagnostic but is not a label-free deployed top-1 metric whenever
top-1 and top-2 differ. The ensemble report separately records label-free
selected-top-1 cell accuracy and gold-aware oracle-best cell accuracy.

### Oracle boundary

The ensemble **oracle** asks whether the gold grid appears anywhere in the
candidate union. It uses labels and is an upper bound, not a deployable
selector. The ordinary ensemble result uses only candidate grids and fixed
source priority/tie-breaking.

## 1. ARC15 hard10 local runs

All rows below use the same ten tasks:
`task_11`, `task_20`, `task_21`, `task_24`, `task_34`, `task_37`, `task_40`,
`task_82`, `task_87`, `task_94`.

| Run | Saved exact /10 | Top-1 exact | Cell accuracy* | Shape | Elapsed |
|---|---:|---:|---:|---:|---:|
| Baseline, medium, 4,096 max tokens | 0/10 | — | 1.00% | 1/10 | 0.19 h |
| Low budget, 1,536 reasoning | 0/10 | — | 69.16% | 5/10 | 0.14 h |
| Medium budget, 8,192 reasoning | 0/10 | — | 81.26% | 9/10 | 0.44 h |
| Compact xhigh, 16,384 budget | 1/10 | — | 75.13% | 7/10 | 0.95 h |
| xhigh tools, 8 tool rounds | 3/10 | — | 23.52% | 3/10 | 1.94 h |
| Standard xhigh tools | 6/10 | 6/10 | 57.03% | 7/10 | 1.65 h |
| Model-AIRV xhigh tools | 7/10 | 7/10 | 57.55% | 7/10 | 1.54 h |
| Adaptive V3 persistent inspection | 7/10 | 7/10 | 75.32% | 9/10 | 2.91 h |
| AIRV2: identity + rot90 | 7/10 | 7/10 | 75.61% | 8/10 | 2.66 h |
| **AIRV4: identity + 3 rotations** | **8/10** | **7/10** | **76.87%** | **9/10** | **5.68 h** |

Elapsed seconds for reproducibility: 689.98, 488.64, 1,573.32, 3,403.20,
6,996.55, 5,957.75, 5,548.06, 10,469.05, 9,565.23, and 20,433.23
respectively.

The compact/medium rows show that cell and shape metrics can look strong
without exact task solutions. Exactness remains the primary ARC metric.

### AIRV4 per-view diagnostic

The saved AIRV4 artifact recorded the following exact counts when each view
was considered independently:

| View | Exact /10 | View time |
|---|---:|---:|
| `identity` | 5/10 | 4,906.57 s |
| `rot90` | **8/10** | 4,678.97 s |
| `rot180` | 6/10 | 4,988.25 s |
| `rot270` | 3/10 | 5,859.29 s |

`rot90` was therefore selected for the follow-up identity+rot90 run. This is
holdout-tuned using the completed AIRV4 labels, so that follow-up is a
diagnostic ablation rather than an independent estimate.

## 2. ARC15 candidate ensembling

The analysis used the two saved candidates from each complete run. A
label-free candidate receives at most one vote per source run; candidates are
ranked by source support, rank-weighted support, and fixed source priority.
All 511 non-empty subsets of the nine complete runs were evaluated.

| Sources | Label-free top-1 | Label-free top-2 | Oracle union | Selected top-1 cell | Oracle-best cell | Sum of component times |
|---|---:|---:|---:|---:|---:|---:|
| AIRV4 | 7/10 | 8/10 | 8/10 | 70.84% | 76.87% | 5.68 h |
| AIRV4 + V3 | 7/10 | 8/10 | **9/10** | 70.84% | 77.94% | 8.58 h |
| AIRV4 + model-AIRV | 7/10 | 8/10 | **9/10** | 70.84% | 77.77% | 7.22 h |
| AIRV4 + V3 + model-AIRV | **8/10** | 8/10 | **9/10** | 71.42% | 77.94% | 10.13 h |

The AIRV4-only top-2 hits include `task_40`; the AIRV4+V3 combination instead
recovers `task_87` but drops `task_40`, leaving top-2 exactness unchanged.
The correct `task_40` candidate exists in the union but loses the generic
tie-break, which is the main selector-calibration failure exposed by this
analysis.

Lower-scoring runs increased oracle cell coverage in some combinations, but
none improved label-free top-2 exactness beyond 8/10.

Full machine-readable results:

```text
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_arc15_ensemble_analysis.json
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_arc15_ensemble_analysis.md
```

## 3. GH200 ARC2 holdout results

### Completed full 30-task Nested-AIRV run

Configuration: xhigh reasoning, 24,576 max tokens, 16,384 reasoning budget,
12 tool rounds, 8 parallel workers, outer views `identity,rot90,rot180`.

| Metric | Result |
|---|---:|
| Tasks | 30 |
| Queries | 50 |
| Task exact | 1/30 (3.33%) |
| Query exact | 3/50 (6.00%) |
| Official ARC task-macro | 2.0/30 (6.67%) |
| Cell accuracy | 1,637/19,142 (8.55%) |
| Shape match | 5/50 (10.00%) |
| Elapsed | 21,846.83 s (6.07 h) |
| Correct task | `53fb4810` |

### Stateful-REPL forced-retry run

This run used the ten-task fast-suite selection and
`--forced-verification-retries 2`. It completed 2/10 tasks and 2/20 queries;
top-1 and top-2 were identical in this run.

| Metric | Result |
|---|---:|
| Tasks | 10 |
| Queries | 20 |
| Task exact | 2/10 (20.00%) |
| Query exact | 2/20 (10.00%) |
| Cell accuracy | 1,810/5,786 (31.28%) |
| Shape match | 4/20 (20.00%) |
| Elapsed | 10,662.17 s (2.96 h) |
| Forced retries | 2 |
| Correct tasks | `53fb4810`, `8f215267` |

### Matched-subset comparison

The original 30-task artifact was rescored after filtering to the exact ten
task IDs used by the stateful run. Both sides contain 20 queries.

| Metric | Original 30-task run, filtered | Stateful forced-2 run |
|---|---:|---:|
| Task exact | 1/10 (10.00%) | **2/10 (20.00%)** |
| Query exact | **3/20 (15.00%)** | 2/20 (10.00%) |
| Cell accuracy | 1,498/5,786 (25.89%) | **1,810/5,786 (31.28%)** |
| Shape match | **5/20 (25.00%)** | 4/20 (20.00%) |

The stateful run gained a complete task (`8f215267`) and 5.39 percentage
points of cell accuracy, but lost query-level correctness on parts of
`16de56c4` and `dd6b8c4b`. It is a modest exact-task/cell improvement, not a
uniform win.

### Runtime comparison on the matched subset

The original artifact does not preserve subset wall-clock timing because its
50 queries were interleaved across 8 workers. Summing per-query durations gives
the following compute-time comparison:

| Runtime measure | Original filtered subset | Stateful forced-2 |
|---|---:|---:|
| Per-query duration sum | 68,820.00 s | 82,306.81 s |
| Average query duration | 57.4 min | 68.6 min |

The stateful queries were approximately **19.6% slower on average**, consistent
with the extra repair turns. Its 2.96 h wall clock is shorter than the full
30-task run's 6.07 h mainly because it evaluated only 10 tasks.

Selected task IDs:

```text
16de56c4  53fb4810  dd6b8c4b  d35bdbdc  8f215267
abc82100  221dfab4  b6f77b65  247ef758  581f7754
```

The official score differs from both task-exact and query-micro accuracy.
`16de56c4` and `dd6b8c4b` each earned one correct grid out of two, while
`53fb4810` earned one out of one: 0.5 + 0.5 + 1.0 = 2.0 task-equivalents.

## 4. Completed ablation and excluded runs

### AIRV2 identity+rot90: complete

The local 3090 follow-up used the same xhigh/tool budget as AIRV4, but exposed
only `identity,rot90` to the model's AIRV helper. It completed at 7/10 top one
and top two, 75.61% saved cell accuracy, 8/10 shape matches, 9,565.23 seconds,
and 560,753 completion tokens. It was 2.14 times faster than AIRV4 but lost
AIRV4's top-two-only eighth solve. Its final artifact is:

```text
/media/jcole75/8T/arc2026-models/qwen38/eval/arc15_hard10_qwen38_27b_xhigh_tools_airv2_identity_rot90.items.json
```

### Fast-inspect partial artifact

`arc15_hard10_qwen38_27b_xhigh_tools_fast_inspect.items.json` is not included
in the main comparison. It contains only ten records from a partial/alternate
inspection path while its summary metadata reports a different task list and
query aggregate. It is useful for trace inspection, not as a matched full-run
benchmark.

## 5. Artifact registry

### Local ARC15 artifacts

```text
/media/jcole75/8T/arc2026-models/qwen38/eval/arc15_hard10_qwen38_27b*.items.json
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_arc15_ensemble_analysis.json
/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_arc15_ensemble_analysis.md
```

### GH200 artifacts

```text
/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_nested_airv3.json
/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_nested_airv3.items.json
/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_nested_airv3.html
/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_stateful_repl_forced2.json
/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_stateful_repl_forced2.items.json
/lambda/nfs/east-3/arc2026-drm/eval/qwen38_27b_arc2_holdout30_stateful_repl_forced2.html
```

### Reproducible analysis code

```text
/home/jcole75/arc2026/scripts/analyze_qwen_arc15_ensemble.py
/home/jcole75/arc2026/scripts/eval_qwen38_27b_arc15_hard10_inspect_fast.py
/home/jcole75/arc2026/scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py
```

Related setup notes:

- [`qwen38_27b_airv_and_tools_benchmarks.md`](qwen38_27b_airv_and_tools_benchmarks.md)
- [`qwen38_27b_holdout30_fast10.md`](qwen38_27b_holdout30_fast10.md)
