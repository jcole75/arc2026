# Qwen3.8 L4 v5 execution results (2026-09-09)

This report covers the archived `public_random15` phase of
`opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5`. It uses the diagnostic archive's task metadata and event
logs. It does not read query labels or inspect predictions to explain runtime.
The score figures are copied from the separate host-side independent score audit;
they are visible diagnostic equivalents, not a Kaggle public/private score.

## Result

The run returned six unique task groups and was externally budget-censored with
nine groups still unresolved. The independent host score is **5.5/15 official-equivalent points** for both top-1 and top-2
(36.7% for each). The full denominator is all 15
tasks; each of the nine censored tasks contributes zero. The audit reports six
query top-1/top-2 hits across 23 queries.

The exact startup-inclusive terminal clock is **5871.352 s**.
The public phase began **1391.386 s** after global run start, ran for
**4438.300 s**, and
ended with public-phase budget censoring. The run had concurrency 15 and four L4
GPUs.

## Score versus time

The archive retains the public-phase start and the latest records checkpoint
(`checkpoint_sequence=7`), but
not the Unix time of each individual task checkpoint. Therefore the machine-readable
curve contains exact points at public start, latest checkpoint, and terminal receipt,
plus the exact completion order with per-task publication times left null. It does
not turn the worker-reported `seconds` values into invented global timestamps.

| exact startup-inclusive clock | top-1 | top-2 | meaning |
| ---: | ---: | ---: | --- |
| 1391.386 s | 0.0 | 0.0 | public phase started |
| 4197.468 s | 5.5 | 5.5 | latest records checkpoint containing all six returned groups |
| 5871.352 s | 5.5 | 5.5 | terminal receipt; nine censored groups remain zero |

The six returned groups were published in this order: `981571dc`, `58490d8a`, `db695cfb`, `8f3a5a89`, `aa4ec2a5`, `8e5c0c38`. Their task-level score
increments were recorded, but the corresponding checkpoint timestamps were not.
The dashboard should display this as a sparse exact curve until a future runner
retains a timestamp with every checkpoint.

## Returned versus censored execution

| cohort | tasks | final `solver.py` state | training checks | training-check errors | completed-step tokens |
| --- | ---: | --- | ---: | ---: | ---: |
| returned | 6 | all six wrote non-stub code and passed the training verifier | 32 | 3 | 1,463,970 |
| budget-censored | 9 | all nine remained the 212-byte initial stub | 41 | 3 | 3,698,570 lower-bound |

For returned records, the authoritative usage object says
`scope=completed_steps_only` and `interrupted_generation_tokens_included=false`.
For censored tasks, tokens were summed from `step_finish` event metadata, so they
are also completed-step counts and omit any interrupted generation tail. The
mean completed-step token count was 243,995 per returned task and
410,952 per censored task.

Returned task details:

| task | worker seconds | solver stage seconds | solver write signal (public-relative s) | training pass (stage-relative s) | top-1/top-2 points |
| --- | ---: | ---: | ---: | ---: | ---: |
| `981571dc` | 941.77 | 941.09 | 920 | 921.075 | 1.0/1.0 |
| `58490d8a` | 1082.35 | 1081.68 | 1061 | 1061.665 | 1.0/1.0 |
| `db695cfb` | 1125.65 | 1125.00 | 1104 | 1104.98 | 1.0/1.0 |
| `8f3a5a89` | 2721.42 | 2720.77 | 2700 | 2700.748 | 1.0/1.0 |
| `aa4ec2a5` | 2772.29 | 2771.69 | 2766 | 2766.606 | 1.0/1.0 |
| `8e5c0c38` | 2805.57 | 2804.88 | 2784 | 2784.859 | 0.5/0.5 |

Censored task details are intentionally shown without any prediction or query
content:

| task | last model event after public start (s) | solver bytes | training checks | tool errors | top-1/top-2 points |
| --- | ---: | ---: | ---: | ---: | ---: |
| `16b78196` | 4367.1 | 212 | 8 | 0 | 0.0/0.0 |
| `2d0172a1` | 4043.5 | 212 | 7 | 0 | 0.0/0.0 |
| `4c7dc4dd` | 4410.4 | 212 | 4 | 0 | 0.0/0.0 |
| `6e4f6532` | 3765.0 | 212 | 4 | 2 | 0.0/0.0 |
| `7b3084d4` | 4294.9 | 212 | 11 | 0 | 0.0/0.0 |
| `88bcf3b4` | 3813.0 | 212 | 2 | 0 | 0.0/0.0 |
| `a32d8b75` | 4427.6 | 212 | 1 | 0 | 0.0/0.0 |
| `dd6b8c4b` | 3825.7 | 212 | 0 | 0 | 0.0/0.0 |
| `faa9f03d` | 3264.4 | 212 | 4 | 0 | 0.0/0.0 |

## Error interpretation

There were three training-REPL errors among returned tasks and three among censored
tasks. The censored group also contains two edit-tool calls with status `error`;
the archived event metadata contains no explanatory error text. No solver stderr
log or model transport failure was recorded. One censored task had three
training-REPL exceptions (`NameError`, `TypeError`, and `AssertionError`), but the
other censored tasks generally had no training-REPL exception and still failed to
write code. Conversely, returned tasks completed despite isolated `KeyError`,
`IndexError`, or `NameError` checks.

The evidence supports a control/execution bottleneck—nine tasks consumed model
steps but never crossed the solver-write boundary—rather than a conclusion that
their transformations were semantically impossible. It cannot establish that any
single error caused a particular task's delay.

## Reproduction and provenance

The derived machine-readable artifact is
`/home/jcole75/arc2026/docs/experiments/opencode_kaggle_l4_v5_execution_results_20260909.json`. The dashboard-ready sparse curve is
`/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5/L4_SCORE_TIME_CURVE_20260909.json`. Both carry source hashes and the explicit timing limitation. The
raw inputs were:

- `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5/diagnostic_artifacts.tar.gz`
- `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5/FINAL_RECEIPT.json`
- `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/opencode_kaggle_l4_solver3_training_public_diagnostic_20260909_proot_v5/INDEPENDENT_SCORE_AUDIT.json`

The audit confirms that query labels were not sent to the solver.
