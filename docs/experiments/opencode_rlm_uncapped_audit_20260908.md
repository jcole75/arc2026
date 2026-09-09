# RLM uncapped timeout and progress audit — 8 September 2026

## Final random15 result (verified after the historical snapshot below)

The run finished with generation exit code zero and a terminal receipt at **02:34:43 UTC**. All **15 tasks / 23 queries** are complete. Host scoring gives **6.5/15 official-equivalent top-1 and top-2 (43.33%)**. The remote startup-inclusive clock is **8,636.17 seconds (143.94 minutes)**, or **2.71 task-macro score points/hour**. The last two tasks contributed zero points. This establishes an attainable score on this reused random15 panel; it does not satisfy the speed goal.

The final observer reports **16,293,901 tokens**: 12,670,231 prompt and 3,623,670 completion, still a **lower bound** because interrupted or in-flight segments may lack usage receipts. Do not treat all prompt tokens as newly generated reasoning.

The seven positive tasks with elapsed times at most 1,327.39 seconds account for **6.0 points**; the later positive task adds 0.5 at 4,615.37 seconds. These are task elapsed times, not an immutable startup-inclusive score checkpoint. The newly installed host checkpoint system first observed the completed random15 much later (9,099.2 seconds after startup); that is an observation timestamp, not the actual finish time. No earlier checkpoint was invented or backdated.

The full120 successor is now running, verified by its live runner PID 3362089 and a 100% GPU-utilization sample. Its first two completed tasks produced 2.0/120 interim points; broad accuracy remains unknown. The original snapshot and comparison evidence below are retained as history.

**Audit snapshot:** 2026-09-08T01:56:34.394740+00:00. This is a read-only audit of the fixed public-evaluation random15 panel. It did not send scores, query labels, or other feedback to the remote model, and it did not mutate remote processes, frozen bundles, or the dashboard.

## Findings

The uncapped random15 run is still active. At the snapshot it had completed **13/15 tasks and 20/23 queries**, with an interim official-equivalent **6.5/15 top-1 and 6.5/15 top-2** on completed tasks. The final denominator score is not available. The bounded predecessor completed all 15 tasks in 1,275.79 seconds and scored **2.0/15 top-1 and 2.0/15 top-2**.

The comparison is encouraging for solve opportunity but does not demonstrate a speedup. The bounded run had a 1,380-second startup cap and most failed rows ended at roughly 1,191 seconds. The uncapped completed tasks range from 347.35 to 5,259.40 seconds. Uncapping removed the reasoned cutoff; it also permits a hard task to occupy a slot for a very long time.

## Matched task results

| Task | Bounded top-1/top-2 | Uncapped top-1/top-2 | Uncapped state | Uncapped seconds | Change |
|---|---:|---:|---|---:|---:|
| `8e5c0c38` | 0.0/0.0 | 0.5/0.5 | complete (2/2) | 1032.50 | +0.5 |
| `6e4f6532` | 0.0/0.0 | 0.5/0.5 | complete (2/2) | 4615.37 | +0.5 |
| `aa4ec2a5` | 0.0/0.0 | 1.0/1.0 | complete (1/1) | 1201.46 | +1.0 |
| `16b78196` | 0.0/0.0 | 0.0/0.0 | complete (1/1) | 2888.53 | +0.0 |
| `7b3084d4` | 0.0/0.0 | — | running (0/1) | — | — |
| `dd6b8c4b` | 0.0/0.0 | 0.5/0.5 | complete (2/2) | 1303.78 | +0.5 |
| `2d0172a1` | 0.0/0.0 | — | running (0/2) | — | — |
| `58490d8a` | 1.0/1.0 | 1.0/1.0 | complete (1/1) | 347.35 | +0.0 |
| `981571dc` | 1.0/1.0 | 1.0/1.0 | complete (1/1) | 867.50 | +0.0 |
| `8f3a5a89` | 0.0/0.0 | 1.0/1.0 | complete (1/1) | 1327.39 | +1.0 |
| `4c7dc4dd` | 0.0/0.0 | 0.0/0.0 | complete (2/2) | 3233.86 | +0.0 |
| `faa9f03d` | 0.0/0.0 | 0.0/0.0 | complete (2/2) | 5259.40 | +0.0 |
| `88bcf3b4` | 0.0/0.0 | 0.0/0.0 | complete (2/2) | 5188.27 | +0.0 |
| `db695cfb` | 0.0/0.0 | 1.0/1.0 | complete (1/1) | 461.04 | +1.0 |
| `a32d8b75` | 0.0/0.0 | 0.0/0.0 | complete (2/2) | 2363.48 | +0.0 |

The six previously zero-scoring bounded tasks that are now nonzero are `8e5c0c38`, `6e4f6532`, `aa4ec2a5`, `dd6b8c4b`, `8f3a5a89`, and `db695cfb`. The two old passes, `58490d8a` and `981571dc`, remain passes. The unfinished tasks are `7b3084d4` and `2d0172a1`; their final contribution is unknown.

Every completed current row is training-verified and source-delivered. The bounded predecessor had only two training-verified/source-delivered rows. This is the clearest explanation for the score jump so far, but it does not isolate the effect of longer reasoning from other run-level differences.

## First verification timing

Neither `LIVE_STATUS.json` nor the archived `records.json` emits an absolute timestamp for the first successful training verification. The report therefore does not invent one. The `seconds` column is the task record elapsed time and is only an upper bound on when training first passed. Helper journal entries do include start times, but they are not task verification events.

## Token accounting

The corrected bounded snapshot reports **3,495,459 tokens** (2,853,756 prompt and 641,703 completion). An earlier 5,314,267 value was stale: it summed shared task stages once per query row (23 rows), while the corrected observer deduplicates by task group (15 tasks). The corrected status marks `exact=false` and `root_usage_incomplete=true`. The archived `model_result.usage_accounting` also says `scope=completed_steps_only` and `interrupted_generation_tokens_included=false`; 13 task groups timed out in both root solver and reserved delivery, so interrupted generations may have unreported tokens. The corrected total is therefore only captured completed-step usage, not verified full provider billing. The original uncapped snapshot at 01:53:34 reported **9,550,448 cumulative prompt+completion tokens** (7,403,468 prompt and 2,146,980 completion); an independent task dedup gives 9,532,936 unique-task root tokens plus 17,512 measured helper tokens. It was marked `exact=false` and `incomplete=true`. A later snapshot reached 14/15 and reports 12,662,193 tokens, still incomplete. Prompt tokens include repeated/cached context and may dominate; completion tokens are reported separately.

## Timeout implementation audit

The source confirms that `--no-task-timeout` is genuinely uncapped at the root scheduler level: `scripts/run_nvarc_opencode_fallback.py:1104,1352-1355` requires single-code mode and zero deadline, `:1553-1560` sets `stop_at` to infinity, and `:1677-1691` waits on worker futures without an outer deadline. `scripts/eval_opencode_precommit_reconcile_arc2.py:3373-3377` writes `deadline_unix: null` into the RLM workspace. The uncapped plan and dispatch receipt also record `no_task_timeout=true`, `no_global_timeout=true`, and null stage/root/run caps.

The setting does retain finite inner guards: `scripts/arc_rlm_support.py:18-21,83-87` limits helpers to two calls at 90 seconds each; `scripts/arc_training_repl.py:38-41,61,67-72` limits each REPL cell with `llm_query` to 100 seconds (105-second client socket) while leaving the persistent server idle timeout disabled; helper input is capped at 24,000 characters and output at 8,192 tokens; the plan sets model context to 65,536 and root output to 32,768. Thus “uncapped” means no root/task/run wall-clock cutoff, not infinite helper/cell/output resources.

## Live wait check

At 01:53:55 UTC on the GH200, both remaining OpenCode processes were alive (`7b3084d4` PID 3364163 and `2d0172a1` PID 3363914), the vLLM engine was alive, and `nvidia-smi` reported 88% GPU utilization with 92,492 MiB of 97,871 MiB used. The OpenCode processes were waiting in `ep_poll` at that sample, and their solver files were still stubs. A follow-up read-only capture check at 01:59:05 and 01:59:21 UTC showed active response capture `000552` growing from 720,896 to 851,968 bytes, a separate capture completing with a 373,750-byte body, and a new active capture `000555`. vLLM metrics at 01:59:56 and 02:00:11 UTC held two running requests and zero waiting while `generation_tokens_total` rose from 3,322,015 to 3,326,301 (+4,286). This establishes forward generation during the later sample. There was one current BrokenPipe at 02:01:19 UTC (capture `000563`, 3,637 bytes, upstream status 200), but it was immediately followed by a normal 100.63-second response (`000564`, 1,351,943 bytes) and another normal response (`000565`, 1,139,540 bytes). That is an isolated request-abort/reliability event, not a repeating 502 loop. The processes remain long-running, and no-task-timeout still provides no watchdog if a future request stalls.

One previously active task (`2d0172a1`) completed after the initial audit with 0.0/0.0 at 6,551.19 seconds. The latest local observer snapshot is 14/15 tasks and 22/23 queries, still 6.5/15 top-1 and top-2, with only `7b3084d4` remaining. This does not provide a final score yet. The queued 120-task uncapped run remains at 0/120 tasks and 0/172 queries with no start marker. It has no score.

## Reproducibility paths

- Current status: `eval_out/opencode_rlm_random_eval15_uncapped_20260907/LIVE_STATUS.json`
- Current archived records: `/media/jcole75/8T/arc2026-runs/opencode_rlm_random_eval15_uncapped_20260907/pilot/records.json`
- Bounded status: `eval_out/opencode_rlm_exploratory_random_eval15_20260907/LIVE_STATUS.json`
- Bounded archived records: `/media/jcole75/8T/arc2026-runs/opencode_rlm_exploratory_random_eval15_20260907/pilot/records.json`
- Full machine-readable audit: `docs/experiments/opencode_rlm_uncapped_audit_20260908.json`

## Random15 score stratified by known research history

A host-only join of the completed task-macro score rows with the provenance audit gives:

| Audited research-history group | Tasks | Queries | Official top-1 | Official top-2 |
| --- | ---: | ---: | ---: | ---: |
| Known learning, rollout collection or validation history | 6 | 10 | 3.5/6 (58.33%) | 3.5/6 (58.33%) |
| No such history found in the audited artifacts | 9 | 13 | 3/9 (33.33%) | 3/9 (33.33%) |
| Entire fixed random15 | 15 | 23 | 6.5/15 (43.33%) | 6.5/15 (43.33%) |

The groups reconcile exactly to the frozen 6.5-point result. Group membership comes from task IDs in the prior provenance audit, never from query correctness. This does not establish that these exact model weights were trained on the first group; no adapter was configured in the reference server, and base-model pretraining is unknown. Both groups had prior evaluation history. The nine-task remainder is a descriptive subset, not a new randomly sampled 15-task holdout or evidence that the goal is met. Their separate standalone runtime was not measured because they shared a concurrent run.

Reproduction: `scripts/stratify_rlm_reference_score.py` with the finished random15 `LIVE_STATUS.json` and `docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json`. The checksummed result is `docs/experiments/opencode_rlm_random15_score_strata_20260908.json`. Two tests verify task-macro weighting, reconciliation and rejection of a live run as final evidence. Separate public-evaluation confirmation remains necessary.
