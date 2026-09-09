# OpenCode historical timeout addendum — 2026-09-08

This addendum refines the September 5–7 quality and efficiency conclusions using the paired public-evaluation archives, the full-concurrency original control, the joint run, and the archived encoding panels. It does not rerun a model, inspect evaluation answers, change a frozen bundle, or claim an L4 result.

The earlier timeout scan intentionally counts any explicit stage timeout. That is useful for finding fragile stages, but its `timed_out_tasks` column combines several different events. In particular, the original/full-concurrency policies deliberately set recovery and final-candidate requests to one second when the primary solver had no useful repair budget. Those rows are policy behavior, not evidence that the root process was killed.

## What the matched archives show

All four paired arms used the same 15-task/19-query panel (`e10d84af...f8ce`), concurrency 15, Qwen3.8-27B NVFP4, prompt-only test inputs, and a 1,380-second startup-inclusive budget. Each has `GENERATION_EXIT_CODE=0`, froze all 15 tasks, and has an independent host-side score receipt.

| Arm | Official top-2 | Startup-inclusive | True solver timeouts | Intentional 1-second recovery/final stages | Unmodified step-cap tasks | Prepass length-censored tasks |
|---|---:|---:|---:|---:|---:|---:|
| Original, seed 20260907 | 4.0/15 | 1,287.43 s | 2 tasks / 3 events | 7 tasks / 30 stage events | 5 | 0 |
| Pseudocode v3, seed 20260907 | 1.5/15 | 1,315.90 s | 8 tasks / 11 events | 10 tasks / 39 stage events | 2 | 5 |
| Original, seed 20260908 | 3.5/15 | 1,287.45 s | 1 task / 1 event | 9 tasks / 33 stage events | 8 | 0 |
| Pseudocode v3, seed 20260908 | 3.0/15 | 1,314.69 s | 2 tasks / 3 events | 10 tasks / 39 stage events | 8 | 5 |

A “stage event” preserves duplicate query rows; the task count is deduplicated by `task_group_id`. The original solver timeout events were about 1,200 seconds. The v3 solver timeouts were about 1,026–1,101 seconds because the remaining shared run budget was smaller after the pseudocode stages. The v3 prepass was allowed 12,288 output tokens with an 8,192-token thinking budget and ended with `finish_reason=length` on six of 19 query rows, five unique tasks, in each seed. This is genuine response-budget censoring and must be separated from wall-clock timeout.

The paired results therefore support a narrow statement: on this reused small panel, original scored 4.0 and 3.5, while v3 scored 1.5 and 3.0, and original finished about 27–28 seconds sooner in both seeds. They do not support a general claim that pseudocode is faster or more accurate. The v3 runs combine an extra length-limited prepass, a different solver step cap, and different remaining-budget solver limits.

Source records and score receipts:

- `/media/jcole75/8T/arc2026-runs/opencode_eval15_original_v3_single_replication_20260907_run2/{original_digits,v3_digits}/pilot/records.json`
- `/media/jcole75/8T/arc2026-runs/opencode_eval15_original_v3_seed20260908_20260907/{original_digits,v3_digits}/pilot/records.json`
- `eval_out/opencode_eval15_original_v3_single_replication_20260907/live_score/LIVE_SCORE.json`
- `eval_out/opencode_eval15_original_v3_seed20260908_20260907/live_score/LIVE_SCORE.json`

The record hashes and exact stage counts are in the companion JSON file.

## Full-concurrency original control

`eval_out/opencode_original_fullconcurrency_eval15_20260906/RESULT.json` is a completed fixed-budget result: 3.0/15 top-2 in 1,245.18 startup-inclusive candidate seconds, 1,277.66 seconds including service teardown, concurrency 15, and 2,639,616 reported tokens. It passes the 1,388.45-second runtime gate and fails the six-point quality gate.

The previous scan reports eight timed-out tasks. Re-reading the nested stages shows zero solver-stage timeouts. All eight are the same intentional one-second `runtime_recovery`, `post_code_primary_candidate`, and `post_code_second_candidate` pattern. Eight unique solver attempts ended at the unchanged-step cap; nine ended after an artifact stop. Thus the score is a valid observation of the deployed fixed policy, but it is not an uncapped capability measurement and it did not give every task an equal repair opportunity.

## Joint policy run

The joint result at `eval_out/opencode_27b_v3_original_joint_eval15_v2_20260906/RESULT.json` is 1.0/15 top-2 in 1,295.49 seconds and passes the runtime gate. It should not be used to rank original, v3 digits, or punctuation intrinsically. The three branches contended for a shared budget and the capture proxy retained abandoned upstream generations after v3 client cutoffs. The original branch has 15 solver-timeout events across 11 tasks, including timeouts as short as 4.38 seconds after the shared budget was consumed. The v3 digits and punctuation source files contain only 11 and 12 unique tasks, respectively, with 12 solver-timeout events each and additional prepass/code-seed length exits. The result is a frozen system outcome with incomplete branch coverage, not a clean matched-policy comparison.

The earlier 5/15 complementary union of separate v3 seeds is a valid offline two-source, two-slot composition when one candidate from each seed is used. The frozen merge code selects at most two distinct source grids per query without query labels. It is not a single-run score and has no demonstrated combined runtime or deployment result.

## Encoding conclusions that survive the audit

The encoding archives have `GENERATION_EXIT_CODE=0` and no inspected model stage ended with `finish_reason=length`. They contain some 600-second `no_write_rescue` timeouts and one-second recovery/final stages, which are fallback policy behavior rather than root process cutoffs. Wave2 digits-r0 has one real solver timeout at 1,200.18 seconds; the other inspected wave2 solver arms have no solver timeout.

The reported fixed-panel scores remain usable as exploratory observations:

| Panel | Replicate scores (top-2 points) |
|---|---:|
| Training A digits / lowercase / uppercase | 9, 12 / 9, 8 / 9, 11 out of 16 |
| Training B digits / border case / punctuation | 14, 16 / 11, 11 / 15, 11 out of 16 |
| Smallest 15 outside holdout30: digits / lowercase | 6, 6.5 / 5, 7.5 out of 15 |

Training A and B are different task panels; the 15 evaluation items are the smallest visible-cell tasks outside holdout30. The lowercase evaluation replicate is explicitly qualified because one task was protocol-unclean and one solver row was incomplete. These results do not establish a general encoding winner, and high training scores do not establish public-evaluation or L4 competition performance. The source report’s token comparison is also a recorded-stage counter, not a complete billing total.

## Which earlier claims are budget-valid

The following remain valid when read as fixed-policy observations:

- A frozen host-side score with complete panel provenance is a legitimate result at its stated budget.
- The full-concurrency original control completed all 15 tasks, scored 3.0/15, and passed the runtime gate.
- The paired original/v3 runs completed all 15 tasks and show the observed score/time differences above.
- The encoding scores and token counters are valid exploratory measurements for their named panels, with the documented lowercase qualification.
- A step cap, output-length limit, or disabled recovery stage is evidence about the chosen policy and scheduler. It is not evidence of what the model would do with unlimited time or output.

The following earlier interpretations were too strong:

- The broad `timed_out_tasks` count does not prove root-run interruption. It needs stage and receipt classification.
- “Pseudocode is faster” is not supported by the paired clocks, and the v3 prepass was length-censored on five unique tasks per seed.
- The 5/15 union is an offline two-source composition, not a one-pass score or a measured competition deployment.
- The 1/15 joint result cannot be used to reject a policy without accounting for shared-budget contention and abandoned requests.
- Training-panel encoding wins cannot be transferred to the harder evaluation set or to L4x4 throughput.

## What is still unknown

These archives do not provide uncapped counterfactual solve times, so they cannot answer how many additional tasks would be solved if the step caps or stage ceilings were removed. They also do not provide a complete, comparable token total for every model and host-fallback stage. The 924.6/925.3-second v3 observations cited in the solve-time report are separate historical frozen runs; they should not be merged with the paired seed20260907/08 archives as if they were the same execution.

Nothing here measures the competition L4 topology or Kaggle’s hidden rerun. GH200 startup, quantization, concurrency, and cancellation behavior remain separate from L4 quality and coverage.

## Recommended measurement correction

For every future policy, report separate task-level counts for solver timeouts, recovery timeouts, candidate timeouts, unchanged-step caps, output-length exits, outer exits, and final publication. Keep startup-inclusive time and task-macro score together. Publish score-versus-wall-time checkpoints at 60, 120, 300, 600, 1,200, and 1,800 seconds only when an immutable checkpoint was actually available; do not interpolate or invent missing curve points. A fair pseudocode comparison must equalize stage budgets and output limits or explicitly count length-censored prepasses as failures. A promising policy still requires a matched run on the actual L4 topology before competition claims.

The machine-readable evidence is in [opencode_historical_timeout_addendum_20260908.json](/home/jcole75/arc2026/docs/experiments/opencode_historical_timeout_addendum_20260908.json). The existing broad scan remains at [opencode_timeout_censoring_audit_20260908.json](/home/jcole75/arc2026/docs/experiments/opencode_timeout_censoring_audit_20260908.json).
