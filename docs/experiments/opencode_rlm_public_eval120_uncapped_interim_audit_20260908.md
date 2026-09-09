# Full-120 RLM interim results audit

**Audit snapshot:** `2026-09-08T10:32:36.445133+00:00` UTC. This is a read-only, label-safe status report for `opencode_rlm_public_eval120_uncapped_20260907`. The run is still active; it is not a final 120-task result.

## Current result

The latest immutable host checkpoint was observed at `2026-09-08T10:17:45.782534+00:00` after `27779.60` startup-inclusive seconds (7.72 hours). It has **104/120 tasks** and **145/172 query records**. The live status snapshot `2026-09-08T10:32:04.227115+00:00` reports `7.96` hours on the same run clock and remains `running`.

The host-side official-equivalent aggregate is:

- completed-task denominator: **51.5 top-1 points and 51.5 top-2 points out of 104** (`49.52%` each);
- full 120-task denominator with unfinished tasks contributing zero so far: **51.5/120 = 42.92%** for both top-1 and top-2;
- completed task rows: 49 at 1.0, 5 at 0.5, and 50 at 0.0 for both top-1 and top-2.

`official_top1_points` and `official_top2_points` are still null because this is an interim host-side checkpoint. Top-2 currently adds no points over top-1. These fields were read after generation for reporting and were not used to steer the run.

## Runtime and token accounting

Concurrency is 15. The latest checkpoint implies about **13.48 completed tasks/hour** and **18.79 completed query records/hour** over its observed 7.72-hour interval. The 103 completed tasks with a numeric per-task time have a median of **2066.39s**, p90 **5097.29s**, and maximum **22101.84s**. One completed failed-closed task has no numeric timing. Grouped query records repeat a task's seconds, so raw record-time sums are not an end-to-end runtime.

The earlier token statement was too strong. Top-level `record.usage` fields are empty, but the archived task records retain provider usage under `stages[].model_result.usage`. After deduplicating grouped rows by task, 103 of 104 completed tasks have root usage. They sum to **49,958,381 prompt + 14,512,190 completion = 64,470,571 root tokens**, exactly matching the live root totals. One measured helper contributes **799 prompt + 253 completion = 1,052 tokens**, matching the reported 64,471,623 total.

The valid root-token lower-bound distribution per task is: total-token median **494,908**, p90 **1,198,725.8**, minimum **76,341**, maximum **4,385,017**. All 103 root-bearing tasks declare `usage_accounting.scope=completed_steps_only` and `interrupted_generation_tokens_included=false`, so interrupted-generation tokens are omitted; these are lower bounds, not exact full-generation costs. Helper accounting remains sparse: 17 helper calls were observed, 1 completed and 16 timed out.

## Archive and exposure split

The 8T distillation archive has **104 task directories with COMPLETE markers / 145 records** at the checkpoint boundary. The retention policy freezes **55 unique reserved tasks**: holdout30 (30), confirmation15 (15), and random15 reference (15), with five tasks overlapping holdout30/random15. Of those reserved tasks, 48 were archived at the snapshot; 56 of the 65 potential-training tasks were archived. `training_started=false` and `training_dataset_built=false`.

A separate provenance-panel audit establishes direct prior-evaluation evidence for **120/120 full120 task IDs**: the six v3 roots and two holdout halves each have terminal records/submissions and aggregate score receipts. It also finds conservative public-evaluation training/collection exposure for **51/120** IDs. The current random15 has direct prior generated/scored evidence for **15/15** and known training/collection exposure for **6/15**. Served-weight training overlap remains unknown, and direct prior evaluation is distinct from training exposure. This is not a historically untouched benchmark.

## Provenance and limits

The serving model is recorded as `Qwen3.8-27B NVFP4` in container `qwen38-nvfp4-opencode-taskgroup-c30`, image `sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d`. The teacher provenance says `pretraining_contents=unknown` and `weight_payload_hashed=false`. Query labels/solutions were not copied into the archive or generation bundle; this audit did not inspect query grids, solver outputs, prompts, or verifier feedback.

The machine-readable report, including exact snapshot hashes, is [opencode_rlm_public_eval120_uncapped_interim_audit_20260908.json](./opencode_rlm_public_eval120_uncapped_interim_audit_20260908.json). The earlier trajectory-efficiency audit remains a separate diagnostic of the first 94 tasks; this report updates coverage, scores, tokens, and runtime without rewriting that analysis.
