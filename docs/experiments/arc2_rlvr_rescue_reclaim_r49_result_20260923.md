# R49: repaired-budget holdout30 result and bounded successor

> September 24 audit: this pair is invalid as a checkpoint comparison. The served checkpoint74 tensor namespace matched no language modules, so the recorded arm differences cannot establish RL gain or loss. Raw scores and traces below are preserved. See [the historical namespace audit](arc2_rlvr_lora_namespace_history_audit_20260924.md).

R49 completed September 23 at 17:41 UTC. The repaired-budget policy scored
**base 7/50 versus checkpoint74 6/50** on the same requested holdout30.
This seed shows no improvement from the adapter under this policy. It does
not establish that the historical best policy was reproduced or that 27B
should be abandoned.

| Measure | Base | Checkpoint74 |
| --- | ---: | ---: |
| Exact top-1 / top-2 outputs | 7 / 7 | 6 / 6 |
| Full output denominator | 50 | 50 |
| Charged seconds | 3,670.89 | 3,675.62 |
| Correct outputs per charged hour | 6.86 | 5.88 |
| Administrative output receipts | 50 | 50 |
| Written-solver output coverage | 14 | 22 |
| Training-verified output coverage | 14 | 18 |
| Tasks with a written solver | 7 | 11 |
| Tasks with a training-verified solver | 7 | 9 |
| Audited capture requests | 440 | 409 |
| Parsed native tool calls | 495 | 473 |

The paired outcome was four outputs gained, five lost and two shared. More
written programs and training passes did not translate into more exact query
outputs. Query labels stayed host-only. Timing charges startup plus arm
runtime, omits cleanup and charges the shared startup separately to each arm;
the actual whole experiment wall time was 7,229.06 seconds. Do not compare
these rates to warm-only throughput as if timing were identical.

## Additional deadline boundary defect

Eight base tasks and six trained tasks produced the administrative error
`task_budget_seconds must be finite and at least 60 seconds`. The rolling
scheduler admitted them late, clamped the effective allowance below a minute,
and the evaluator incorrectly applied the user-configuration minimum to that
runtime allowance. They remain wrong/missing outputs in the full denominator;
the receipt count must not be described as complete model execution coverage.

The local repair records the original configured allowance separately and
permits a positive sub-minute allowance only with a valid bounded scheduler
receipt. It preserves the shortened deadline, does not round it up to a
minute, and still rejects an invalid direct caller configuration. Six boundary
cases and four malformed-receipt cases were added. The budget/contract suite
passed 22 tests and the evaluator integration suites passed 126 tests.

This local fix is **not deployed into frozen R49 or R50**. R49 evidence is
preserved, and R50 intentionally remains the rescue-workflow-only comparison.
Apply and record the boundary repair explicitly in a subsequent new bundle.

## R50: explicit historical rescue-workflow ablation

The standing authorization to conduct bounded research and keep the GH200
productively occupied is used for one fresh base/checkpoint74 pair, one hour
maximum per arm. This is not an automatic prompt switch or a long RL run.

R50 changes the rescue sequence only: produce/capture the first candidate
without thinking, verify it on training pairs, then restore thinking and enter
the separate repair stage if needed. The default remains thinking-enabled
rescue; the evaluator has an explicit `historical-first-candidate` option for
this ablation. R49's initial SWE/user prompts, quick-conclusion addition,
nonthinking compaction, model, adapter, seed, task order, panel, concurrency,
deadline accounting and time-reclaim fix are unchanged. This tests the
workflow found by the [historical prompt audit](arc2_historical_prompt_audit_20260923.md),
not the entire September 15 setup.

- Run: `arc2_rlvr_firstcandidate_ablation_r50_20260923`.
- Service: `arc2-rlvr-firstcandidate-ablation-r50-20260923.service`.
- Bundle: 52 files; only `rlvr/run_rlvr_matched_dev32_20260922.py` differs from R49.
- Manifest SHA256: `c82d5b309d09c4ac568736398bd2a14b3b8b007ed2dcb5dbb04dd03e810cff55`.
- Dataset manifest: `d25726444c56b51844f7a652ab984e88f832fdbc154b59f585186ded437245cc`.
- Checkpoint74 adapter: `33e822f1176f26f24ffe6cfe0caa912eacba592a9394bdc4b7a2cea9fcb59127`.
- Launch verification: 100 actual generation requests, 123 parsed native tools,
  GPU utilization 89%, fresh requests within four seconds; initial system and
  tool-schema hashes match R49. The actual worker command contains the explicit
  historical rescue flag. No optimizer update occurred.
- Follow-up stage acceptance observed 37 rescue requests with thinking disabled
  and five requests containing the separate repair prompt after restoring the
  model default, with GPU utilization 100%. This verifies that the intended
  handoff is being exercised, rather than merely advertised by a CLI flag.

## Dashboard repair

The collector's archived payload had reached 265 MB and repeatedly exceeded
its 40-second compressed-SSH timeout. It now transfers explicit gzip data with
a 120-second transfer allowance and retains all traces. Two live refreshes
completed in 53 and 59 seconds, transferring about 90 MB compressed. The
dashboard now shows R49's final scores and R50 as the current run. Four dashboard
view tests passed. This resolves failed transfers; the current full-history
collection is still a large payload rather than an incremental feed.

Evidence: [R49 receipts](arc2_rlvr_rescue_reclaim_r49_result_20260923/work/dev32/RESULT.json),
[coverage/error audit](arc2_rlvr_rescue_reclaim_r49_result_20260923/COVERAGE.json),
[R50 preflight](arc2_rlvr_firstcandidate_ablation_r50_dispatch_20260923/PREFLIGHT.json),
[R50 launch verification](arc2_rlvr_firstcandidate_ablation_r50_dispatch_20260923/LAUNCH_VERIFIED.json),
[actual stage-mode check](arc2_rlvr_firstcandidate_ablation_r50_dispatch_20260923/STAGE_MODE_CHECK.json).
