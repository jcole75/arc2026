# Swift Qwen3.8-27B OpenCode deployment screen

The user proposed `ukisai/Swift-Qwen3.8-27B-GGUF`. A bounded screen is justified because the [creator's model card](https://huggingface.co/ukisai/Swift-Qwen3.8-27B-GGUF) reports about 24–27% fewer mean tokens on coding benchmarks. These are the creator's results for other checkpoint formats, not independently reproduced ARC or GGUF results. The question here is whether this deployment produces useful programs sooner in our actual OpenCode harness.

The finite local comparison is running on the RTX 3090. Both full model-file hashes were verified before inference. No Vast or Kaggle GPU time is allocated to this pilot.

## Frozen comparison

- Source solver: the frozen bundle for `opencode_rlm27_ctx65k_n30_c16_sjf_batch8192_20260913_v1`, including the RLM training REPL, training-pass stopping, early solver artifact contract, and matched compaction policy.
- Panel: the four lowest `visible_task_cost` tasks from `disjoint_public_eval30_seed20260912`: `78332cb0`, `7b5033c1`, `d35bdbdc`, `4c3d4a41`. They contain eight test outputs. Selection uses visible training pairs and query inputs, not query labels or historical scores. This is an exposed diagnostic subset, not confirmation evidence.
- Base: local `Qwen3.8-27B-UD-Q4_K_XL.gguf`. Treatment: `Swift-Qwen3.8-27B-Q4_K_M.gguf`, revision `b12fc8f44af7bdf31a3c3309891acb345d3106a2`, expected SHA-256 `ad5811e291431bd0de1cec0c4004a5eac98daee9850882edac69a823209e88ab`.
- Same llama.cpp binary, two task slots, 65,536 tokens per slot, Q8 KV, 32,768 output allowance, thinking enabled at xhigh, no separate reasoning-token ceiling, seed 20260910. Full GPU weight offload is requested with automatic fit disabled; an allocation failure invalidates the arm rather than silently shrinking context or offloading layers.
- Speculative decoding is disabled for both arms. Each has a 1,200-second startup-inclusive run budget, with no individual task wall timeout. Cleanup is recorded in charged time. An unfinished task at the global boundary is censored, not a natural completion or an infrastructure crash.
- Public query labels remain in the host scorer, outside the isolated solver filesystem. The scorer checks that submission and records checkpoints agree before publishing output-weighted top-1 and top-2 counts. Model HTTP requests, responses and usage sidecars are retained.

The isolated sandbox, persistent REPL and model relay passed the CPU integration smoke. The host scorer passed checks for multiple outputs per task, a second-attempt hit, partial completion and mismatched atomic checkpoints. Both models allocated two 65,536-context slots. Swift's corrected run is returning successful model calls with usage, at roughly 28 generated tokens/second per active slot in the initial two-slot interval. This is a throughput observation, not an ARC improvement claim.

The base capacity preflight was stopped while its model read competed with the ongoing model download and Vast archive on the NTFS data disk. No OOM or ARC outcome was observed. It is excluded from the scored comparison; do not interpret that disk-contended load as model speed.

Two transport-only attempts were invalid and retained outside the current scored run. The first exposed a compaction-policy integration bug: its caller omitted the configured served model ID and fell back to the GH200 alias. The caller now passes `args.model_id`; four regression cases cover both compaction policies and both IDs. The second exposed Ubuntu's different user-namespace permissions in an ordinary systemd service. The controller now runs under the existing Codex `chatgpt` AppArmor profile and repeats the exact sandbox/REPL smoke inside that service before model loading. No global host security setting was changed. The controller also rejects an error-only/no-inference result instead of calling its zero process exit a completed model evaluation.

The corrected immutable run is `swift_qwen38_27b_local3090_20260913_retry2`, with Swift first and base second, fixed before inference. It reuses the just-verified model hashes only after checking unchanged file identity, size and modification time. The first Swift task completed in 149 seconds, passed the training verifier, and missed its held-out query. Its reasoning text is present; a zero `reasoning_tokens` field reflects the backend's missing breakdown, not disabled thinking. Total completion tokens include reasoning. Final comparison results are pending.

## Decision and limits

Compare valid code, training-verified programs, host-scored outputs, completion tokens, decode rate, first useful artifact time, and startup-inclusive wall time. Inspect tool/parser errors and reasoning effectiveness at the level of observable behavior. Four small tasks can justify a larger test; they cannot establish retained ARC accuracy. The two Q4 files use different tensor layouts, so this measures deployments and does not isolate the Swift adapter causally. Local 3090 timing is not measured L4x4 performance.

If the screen is promising, repeat on the full frozen30 and then a separate confirmation15 with the policy frozen. Do not promote on token reduction alone or change the protected primary based on this small pilot.

Current artifacts: `/media/jcole75/8T/arc2026-runs/swift_qwen38_27b_local3090_20260913_retry2/`, with immutable `PLAN.json`, model hash receipt, per-arm logs, submissions, records, HTTP captures and host score curves. Earlier directories retain invalid integration evidence. Dispatch evidence is under `eval_out/swift_qwen38_27b_20260913/`. The local dashboard registers this pilot separately from the GH200 run.
