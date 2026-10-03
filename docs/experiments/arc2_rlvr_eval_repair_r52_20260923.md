# Corrected evaluation deployment, September 23

The final replacement is **R53**. R52 was stopped early, before any scored output returned, when a further local test exposed generated-solver timeouts escaping as worker crashes. Its 74 request traces and stop receipt remain preserved; do not use the partial run as efficacy evidence. The additional repair returns a failed model-artifact outcome while preserving its task stages and protocol receipts. R53 tests the exact frozen harness on one training-only solver canary in **each** arm before admitting the holdout panel; this acceptance time is charged inside that arm's hour.

At 21:26 UTC R53's base canary had passed and its real holdout evaluation was observed at 56 model requests and GPU100%. Check `LAUNCH_VERIFIED.json` for the later capture audit. No efficacy result is available at launch.

The dashboard collector also needed repair: retransferring the full historical payload repeatedly exceeded its 120-second allowance and left stale current-run state. Active-model refresh now fetches only the current comparison, merges it with locally retained complete archived details, and updates current status. The first verified refresh took 2.14 seconds; no archived trace was stripped. Six dashboard tests, including retention of historical detail, passed after that change.

The user authorized repairing the earlier evaluation defects before the ThinkingCap comparison. R49 and R50 remain unchanged historical evidence. Their results are not evidence that the strongest historical inference policy was reproduced or that long RL is justified.

## Repairs

- **Late dispatch:** validate the configured allowance separately from the remaining scheduler window. A sub-minute effective allowance is valid only with the scheduler receipt; an expired window is never rounded up. A worker with no usable time gets an explicit not-attempted receipt instead of a configuration exception.
- **Actual deployment:** the bundle gate executes the frozen budget helpers, verifies that the actual evaluator calls them, checks rescue-time reclamation, and rejects the old late-worker failure. A local fix alone no longer satisfies the gate.
- **Rescue/repair coupling:** first-candidate capture is an independent explicit control. Thinking-enabled rescue can now deliver a solver, receive training verification and enter the separate repair stage. Existing callers without the flag retain legacy behavior.
- **Policy drift:** the evaluation command no longer inherits mutable RL rollout defaults. The new effective plan specifies the original SWE/task prompt, no quick-conclusion addendum, default compaction, external training boards, all query inputs once, thinking-enabled candidate capture followed by repair, c15 and the existing multi-test-first holdout30 order. The old source plan is retained as `PARENT_SOURCE_PLAN.json`, not represented as the current plan.
- **Wire settings:** the capture proxy records explicit temperature1/top_p0.95/top_k20/min_p0/penalties and `enable_thinking=true, reasoning_effort=xhigh` without altering messages or tool schemas. Conflicting settings fail the gate. The template already defaulted to xhigh; this corrects reliance on an implicit default, not an observed thinking-off condition.
- **Coverage:** administrative receipts, actual model attempts, written solvers, training-verified outputs, deadline skips and worker failures are separate. Infrastructure failures invalidate the comparison rather than silently counting as completed model execution. Missing outputs still score zero against all 50 outputs.
- **Clock:** each arm starts its own clock before its server launch. Startup, evaluation, proxy shutdown and server cleanup are all charged within 3600 seconds. Host solver verification also observes the enclosing deadline. Warm-only time is not reported as end-to-end throughput.
- **Acceptance:** real tool execution, long-input generation and a native solver-writing/training-verification canary precede the pair. A ready process is insufficient.

This is an explicit corrected comparison policy, not an exact reproduction of the September15 nonthinking rescue policy and not a claim that these settings maximize ARC accuracy. A fresh base runs on the new serving stack to isolate the candidate-model comparison. Policy improvements relative to R50 are not a single-factor ablation.

## Validation and provenance

116 focused regression tests passed, covering budget contracts, rescue/repair, tool capture, host isolation, source gating, full-denominator scoring, generated-solver timeouts during training/query execution or an already-expired deadline, and dashboard classification. The copied frozen evaluator was separately checksum-checked, its CLI loaded, and the native canary passed with real model requests. Token accounting preserves unknown reasoning-token counts as unknown when the backend omits that telemetry.

R51 native acceptance: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_thinkingcap_acceptance_r51_20260923/solver_explicit/RESULT.json`, PASS, 31.45 seconds, one solver written and training-verified, five completed model requests, seven parsed native calls. This is a single official-training sanity task, not a holdout result.

R53 root: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_thinkingcap_matched_holdout30_r53_20260923`.

User service: `arc2-thinkingcap-matched-holdout30-r53-20260923.service`.

Bundle manifest SHA256: `2ed3264c4b1a36a8849f30fc5812a1a05e5378fccd9d0ff08af4c0f946e351c3`.

Evaluator SHA256: `a2008a57ec6681a80dd74913acd14347ab8d4b0b970166f5fff3a228ea85e7f6`.

Dataset: `dataset_holdout30_v3`, manifest `d25726444c56b51844f7a652ab984e88f832fdbc154b59f585186ded437245cc`; 30 official evaluation tasks / 50 outputs. The public panel is repeatedly used development evidence and remains excluded from RL training. No extra dev32 reservation.

Pinned serving image: `sha256:785fd756b4ae1cacda7612cb859dbf227330e8ced9a6fdea42e9379128bebce0` (vLLM0.29), qwen3_xml tools, qwen3 reasoning, MTP2, 262144 server context, 65536 client context, 32768 configured output ceiling (OpenCode actually requests 32000 in the canary), 40GiB KV, c15. Both models use the same explicit sampling and seed2026092301, base first. No LoRA, optimizer step or further RL occurs.

Inspect `work/compare/STATUS.json`, per-arm `eval/COMMAND.json`, `SERVER_COMMAND.json`, `SCORE.json`, `EXECUTION_INTEGRITY.json`, `TOOL_INTEGRITY.json`, captures and final `RESULT.json`. Report exact outputs, paired gains/losses, attempted and solver coverage, failures, token use and charged correct outputs/hour. Historical R49/R50 clocks excluded cleanup and their settings differ; do not treat them as matched arms against R52.
