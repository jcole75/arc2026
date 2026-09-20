# Pre-RL inference research handoff — 2026-09-19

This freezes the inference and routing evidence immediately before the GH200
switched to the new harness-adaptation RL campaign.  Query labels were applied
host-side after generation froze.  None of the results below authorizes a
competition-policy change by itself.

## Deployment-style full-public runs

The best final policy tested before the switch was the Qwen3.8-27B NVFP4/vLLM
OpenCode quick-conclusion harness at concurrency 15, with a 1,200-second
per-task cap and a one-hour startup-through-cleanup clock.  It processed the
full public120 queue ordered by visible test count, so the completed prefix was
multi-test-heavy rather than a random sample.

| run | returned tasks | exact top-2 outputs | official task points | charged time | exact outputs/hour |
|---|---:|---:|---:|---:|---:|
| cap run 1 | 33/120 | 7 | 3.1667 | 3605.72s | 6.99 |
| cap run 2 | 34/120 | 11 | 5.0000 | 3603.54s | 10.99 |
| pooled | — | 18 | — | 7209.26s | 8.99 |

**Immediate pre-switch result.**  Cap run 2 was the last completed inference
experiment before the GH200 was handed to RL.  Its sealed run ID was
`opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1`.
Top-1 and top-2 were both 11 exact outputs, the legitimacy audit passed, and
the terminal decision selected the capped policy over the earlier uncapped
full-public control (3 exact outputs, 1.3333 official points, 3.00 outputs/hour).
That decision means the 1,200-second cap remains the frozen inference baseline;
it does not mean the 10.99/hour replication is the expected rate.

The second run completed all three 3-test tasks and 31 two-test tasks, covering
71 query outputs; it never reached a one-test task.  Its legitimacy audit
passed and no query labels were deployed.  The 11-output replication is a
useful result, but stochasticity remains large: the otherwise matched first run
returned only 7 outputs.

These runs did **not** exceed the historical one-hour 30-task multi-test-panel
reference.  That panel produced 18/43 outputs in 3604.20 seconds (17.98/h) on
challenge seed 17 and 17/43 in 3604.92 seconds (16.98/h) on reverse-random seed
18.  The earlier 18/43 and 17/43 runs used a fixed 30-task panel and therefore
must not be presented as matched full-public controls.  They establish the
current inference harness's observed upper range, not the expected public120
rate.

Evidence:

- `opencode_quickconclusion_full120_taskcap1200_result_v4_20260919.json`
- `opencode_quickconclusion_full120_taskcap1200_rep2_result_v1_20260919.json`
- `opencode_quickconclusion_full120_taskcap1200_rep2_terminal_decision_v1_20260919.json`
- `opencode_c15_task_allocation_three_run_interpretation_20260915.json`

## Candidate repair

On a separate task-disjoint 16-task/17-output development panel,
first-candidate thinking repair improved exact outputs from **6/17** to
**13/17**.  Repair OFF finished in 1337.71 seconds at 16.15 outputs/hour;
repair ON finished in 2310.28 seconds at 20.26 outputs/hour.  Official task
points rose from 6 to 12.  This was a strong single-seed development result,
but it was a natural-completion dev16 experiment rather than the multi-test
one-hour queue, so its rate must not be compared directly with the 18/43,
17/43, or public120 capped runs.  It remains promising and unconfirmed.

The related candidate-bound verifier-receipt replication did not reproduce a
gain: treatment and control both scored 6/49 on seed 20.  Its two-seed pooled
advantage came entirely from seed 19, so that specific treatment was rejected.

Evidence:

- `opencode_first_candidate_repair_dev16_pair_result_20260919.json`
- `opencode_c15_first_candidate_receipt_replication_seed20_result_20260919.md`

## Cheap admission and prioritization signals

The model's repeated yes/no self-assessment was not a reliable hard router.
Retrospectively it had AUC 0.696 for whether a task had ever been solved, but
the permutation p-value was 0.151; for repeatedly fast solves its AUC was only
0.462.  A prospective 30-task pair produced 2 outputs after self-assessment
versus 0 for its matched control, but each arm completed only one or two tasks.
The follow-up output-utility replication tied at 2 outputs while the composite
treatment was slower (4.90 versus 5.98 outputs/hour).  The yes/no screen is not
promoted.

Direct-grid leave-one-training-pair-out pixel accuracy was more informative.
On dev16 its AUC for OpenCode solves was 0.75.  On the public30 replication the
single-sample AUC was 0.68 (exact one-sided permutation p=0.049); averaging two
samples raised it to 0.735 (p=0.0178).  At the preregistered 0.8 cutoff it kept
6 of 10 observed OpenCode solves but rejected 4, so it is suitable only as a
priority feature with at least 20% exploration, never as an exclusion gate.
Across all public120 tasks, two direct-grid samples had Spearman pixel-accuracy
correlation 0.791 and selected 40 tasks at the 0.8 mean cutoff.

Evidence:

- `qwen27_selfassess_yesno_public30_result_20260919.json`
- `qwen27_yesno8_admission_pair_result_20260919.json`
- `qwen27_outpututility_final30_pair_result_20260919.json`
- `qwen27_loo_direct_grid_pair_result_20260919.json`
- `qwen27_loo_direct_grid_full120_replication_result_20260919.json`

## Why the program switched to RL

Inference-policy work found useful mechanisms, especially multi-test-first
allocation, the quick-conclusion prompt, the 1,200-second task cap, and
first-candidate repair.  It did not deliver a stable gain over the historical
best: the latest matched cap replications ranged from 6.99 to 10.99 exact
outputs/hour, versus roughly 17–18/hour in the strongest historical 30-task
runs.  Cheap hard routing also discarded real solves.

The earlier two-update RLVR adapter was not a success: it scored 2/8 versus
3/8 for the frozen base on a matched task-disjoint dev8 and was slower.  It is
frozen unpromoted.  The next experiment therefore uses a fresh zero-effect
adapter, denser query-dominant verifier reward, a corrected native OpenCode
trajectory capture path, and checkpointed matched evaluation.  Training reward
or adapter movement alone cannot justify continuation; the trained policy must
improve disjoint exact outputs per charged hour without a material official
score loss.

Evidence:

- `arc2_rlvr_update2_dev8_pair_result_20260919.md`
- `arc2_harness_adaptation_rl_goal_20260919.md`
