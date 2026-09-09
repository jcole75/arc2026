# Matched random-15 RLM trajectory audit

Root follow-up at16:28UTC: a read-only vLLM metrics snapshot reported11,068,752
prompt tokens and2,407,348 generated tokens for the current server lifetime,
with4 running requests and0 waiting. The container's inspected start time was
15:18:02.269539587UTC, matching the RLM arm start and following the original
arm's server shutdown. These13,476,100 combined server-counter tokens include
preflight, compaction and in-flight work; they must not be confused with the
completed-task receipt sum below or presented as final per-task usage. Raw
metrics and attribution are preserved under the run's
`rlm/runtime_metrics_snapshots/1788884882{,_attribution}.json` on the8T archive.

Generated 2026-09-08T16:22:21Z from the current archived runtime snapshot. This is a runtime and training-trace audit only. It does not read or use test predictions, expected outputs, official per-task correctness, or host labels to choose interventions.

## Scope and provenance

The audited arm is the Qwen3.8-27B text RLM arm in `opencode_rlm_matched_random15_20260908`. The frozen plan specifies 15 tasks, 23 queries, concurrency 15, seed 20260910, 65,536-token root context, 32,768-token root output, `no_task_timeout=true`, `max_agent_steps=0`, `max_unmodified_solver_steps=0`, `stop_on_training_pass=true`, and the default compaction policy. The paired plan is an original-policy/RLM comparison; this file covers the RLM arm only.

Evidence files:

- `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/pilot/records.json` (SHA-256 `eb8af98be1b8c2679e21cdc285f487a5841b21447ea965b4f0a579f13ebf3a67`)
- `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/pilot.log` (SHA-256 `2b7ac8f4080537c5d2efc33dd3e511572239d4f0b1a44ee868b48b05a202e3a1`)
- `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/proxy.log` (SHA-256 `6fd2fe0badd5f8534db715bece2c94e31eec2bc13f0ee53ffbd9a5345add47ad`)
- `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/PLAN.json` (SHA-256 `91b24c0fa9198b3cadab14dd00bd713ed139625a777a6f524f8733936fae5286`)
- `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/DISPATCH_RECEIPT.json` (SHA-256 `6791e05d96fbfd193393312486a94b0c64a407a70b12ecaa822e4d003010536f`)

The current records snapshot contains 15 rows for 11 unique task IDs. Four task IDs (`4c7dc4dd`, `8e5c0c38`, `a32d8b75`, and `dd6b8c4b`) each appear twice with `test_index` 0 and 1. These are per-query task-group rows emitted from one solver trajectory, not evidence of duplicate model generation. The archive's `merge_stats` reports 14 records used and 14 filled attempt-1 slots, so raw-row sums must not be used for task-level elapsed time or token totals; use one completed solver trajectory per task ID and retain query-row counts separately. For `dd6b8c4b`, the two query rows also differ in publication-state metadata, so task publication should be taken from a task-level durable marker rather than one query row.

The remote controller PID from the dispatch receipt was 4039838 on `ubuntu@192.222.56.189`; a read-only process check found it still live. The record snapshot was last modified at 2026-09-08T16:20:38Z and the proxy log at 2026-09-08T16:20:48Z. The dispatch receipt is a pre-run receipt and still says `queued`; it is not used as the live-state source.

## Runtime and token accounting

After task-ID deduplication, the 11 completed-task rows in this snapshot account for:

- 20,748.14 seconds of summed per-task elapsed time; mean 1,886.19 s, median 1,990.93 s, p90 3,319.95 s, maximum 3,645.58 s.
- 20,737.12 seconds in the root solver stage. The 11.02-second difference is per-task wrapper/collection overhead. The 180.013 seconds of helper-stage wall time is nested diagnostic work and must not be added to the top-level task totals.
- 7,302,400 provider-reported root solver-stage tokens: 6,034,743 input and 1,267,657 output. This is a lower bound because native compaction requests and the two helper stages have no usage in this record schema, and the run has incomplete live coverage.
- 286 root model steps, 306 root tool calls, 1,003 recorded model events, and 29 training snapshots. Tool calls were 188 `bash`, 88 `read`, 18 `write`, 10 `edit`, and 1 `glob` across the 11 unique task rows.
- 2,759,865 captured reasoning characters. Provider usage reports zero separate reasoning tokens for these root stages; the character total must not be presented as provider reasoning-token usage.

The 15-way concurrency means summed task time is not wall time. The earlier solver checkpoint interval from `metadata.started_unix=1788880792.243` to `last_checkpoint_unix=1788883584.919` was 2,792.68 seconds; later rows extend beyond that checkpoint. Throughput comparisons must therefore retain both per-task service time and the shared wall interval, and must record the snapshot time alongside the aggregate.

Two helper stages (`rlm_helper_1`) each consumed 90.006 seconds and ended with `TimeoutError: timed out`; neither has provider usage. Their 180.013 seconds are nested diagnostic work, not additional top-level task elapsed time, and should be reported separately from generated-token throughput.

The proxy log contains 15 `BrokenPipeError` lines among 31 log lines. The current log does not bind those disconnects to task IDs or stages, so this is a runtime warning rather than proof that they caused any particular task's delay. The proxy error evidence should be retained when the run is finalized.

## Candidate-delivery and repeated-work findings

1. **The current record does not expose an early-source publication time.** The frozen plan and metadata contain no dedicated `early_source_capture` or source-queue field. `code_delivery.enabled=false` describes the explicit rescue/delivery stage, not every write during the root loop. The training snapshot journal does contain 29 snapshots with source byte counts/hashes and pass status, but it does not bind an intermediate snapshot to a host-visible candidate publication event. Every unique row's first training snapshot failed at about 1.0–1.1 seconds and its only passing snapshot was the final snapshot. The four longest root stages reached their final passing snapshot at 2,490.1 s, 2,790.7 s, 3,318.8 s, and 3,644.5 s. This establishes a final-training-pass stopping boundary; it does not establish that an earlier source was absent or invalid. `stop_on_training_pass` intentionally stops at the first observed pass.

2. **The wrapper compaction field is disabled, but native compaction-shaped traffic is present.** Every solver stage reports wrapper `context_compaction.enabled=false`, `threshold_chars=0`, and `tail_chars=0`. A read-only inspection of the live native HTTP capture found 67 completed no-tools requests with `max_tokens=32000` and only one system plus one user message, which matches the shape expected for hidden native compaction requests. Four additional no-tools requests used `max_tokens=8192` and are treated as preflight-shaped calls. The capture does not contain the native SQLite `agent=compaction` field, so the exact native compaction count remains unknown; 67 is recorded as compaction-shaped HTTP evidence. The root still has no task-level ceiling: `no_task_timeout=true` and the root max-step limits are zero, while the declared 900-second adaptive stage settings remain stage-local. This combination is consistent with the 33–47 minute individual tails. The queued nonthinking arm is therefore intended to compare hidden compaction policy against this default arm; this audit does not call the current run a no-compaction control.

3. **Helper timeouts and per-query row expansion are distinct overheads.** Two 90-second helper calls timed out without usage. Separately, four task IDs have two query rows with identical trajectory timing/usage because the task-level solver result is reused for multiple queries. For `dd6b8c4b`, one query row has `submission_candidate_available=false` and the other true; this is insufficient to infer a finalization race. Aggregation must deduplicate by task ID for runtime/token totals while retaining the query-row denominator for coverage.

## Recommended next measurements

- Run a label-free paired early-source arm that retains a runnable hypothesis and publishes immutable source checkpoints before final training verification. Measure first durable-candidate time, final verification time, and usable coverage separately. This directly tests the delivery boundary above; it is not the already-queued nonthinking-compaction arm.
- Run a one-factor future stopping-policy comparison with the same model, prompt, panel, concurrency, and seed. Keep the natural-completion control, and only make a bounded arm useful by preserving a verified early candidate before the bound. Report coverage and wall time; do not treat a timeout as a valid completion. This is a future measurement design, not an active-run cutoff or a recommendation for an arbitrary tiny cap.
- Measure helper policy independently: disable the helper after a root candidate is training-verified versus allow one bounded helper call. The current data justify this as a throughput ablation because two calls consumed 180 seconds with no usage, but they do not establish whether helper calls improve score.

Deduplicating raw records and requiring a durable finalization marker is a measurement-pipeline correction rather than a model ablation. It should be applied before comparing any future arm.

The nonthinking-compaction, pseudocode, and visual arms are already queued or separately staged experiments. They should remain separate from this diagnosis: compaction tests native context-policy cost, pseudocode changes representation, and vision changes input modality. None isolates the final-pass publication boundary or helper timeout overhead identified here.

## Limitations

This is an as-of snapshot of 11 completed task IDs from a still-live 15-task controller; the remaining 4 task IDs are not included in these aggregates. It is not a terminal result and makes no public score claim. Helper usage is incomplete, native compaction usage is absent from the record totals, proxy failures lack task binding, and the task/query relationship is inferred from safe metadata. No test query outputs, gold labels, or per-task correctness were read or used to select the recommendations.
