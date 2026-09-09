# Autonomous artifact-delivery ablation

The all-9B public run exposed repeated normal agent exits without saving a solver. Native compaction continuation invited clarification. The new opt-in `--autonomous-artifact-contract` adds a persistent instruction requiring an autonomous best-supported hypothesis and a saved solver. It changes neither reasoning/output budgets, tools, verifier policy, nor helper settings.

The native CPU canary in `eval_out/opencode_autonomous_contract_native_20260908/RECEIPT.json` shows that additive instructions preserve the native provider prompt before and after compaction. An explicit build-prompt replacement does not, and is avoided. The evaluator records the instruction/config hashes with each stage and includes the contract in its protocol identity. Default invocations do not change. This solver-specific instruction is not enabled for the queued pseudocode teacher.

Validation: 29 helper/native-timeout tests plus four evaluator integration tests passed. The latter verify default byte preservation, additive-only config changes, and effective configuration at the native stage boundary. These tests establish plumbing, not model compliance.

A local RTX3090 two-task public-training integration smoke was dispatched using the existing Qwen3.5-9B Q4_K_M model, with two workers, 65536 root context, 32768 output cap, and historical helper budgets. Its server reserves 131072 context per slot and enables native thinking without a reasoning cutoff. Tasks are 332efdb3 and d4c90558; query labels were removed from inputs. Artifacts and exact argv are under `/media/jcole75/8T/arc2026-runs/opencode_local9b_autonomous_smoke_20260908`. The managed controller waits for model health and automatically releases its owned server afterward. No new model download or Vast spend is involved.

This is only a training integration smoke. Quantization, runtime, panel and hardware differ from the active GH200 run, so it cannot establish a public score gain or matched speedup. A separate prepared public random15 bundle isolates the contract against the existing all-9B baseline. That bundle must pass scheduling/admission and run before any efficacy claim. Active/frozen runs are unchanged.

## Fixture-order correction before public dispatch

Independent integration review found that initial wiring configured the native instructions after capturing the host verifier fixture, so the later config restoration could strip the opt-in and mark it as a protected mutation. The running initial local smoke is explicitly ineligible as a passing gate (`KNOWN_INTEGRATION_INVALID.json`); its source-delivery observations remain diagnostic only. Current code applies the trusted instruction before host fixture capture, protects the instruction file, and includes its identity in both fallback resume manifests and top-level metadata. Regression validation and a fresh local integration run are required before the public ablation dispatch. No active GH200 configuration was changed.

The fixture restoration and fallback resume regressions now pass (6/6 integration tests). The initial local diagnostic was stopped with its owned harness shutdown handler, and its server was verified inactive. The corrected test is dispatched in the separate `_fixed` archive with new service identities and fresh source hashes. It is not yet a completed result.


## Remote staging and live integration observation

The corrected public bundle is now copied to the GH200, but is **not queued or running**. Root independently validated the actual driver-generated command against the frozen baseline and verified all 25 files remotely. Manifest SHA256: `7136c9fb8220a49e48504d204c3acf63b078289b0162e47e9e943ecf3eca06aa`. The remote public-input preflight confirms 15 tasks/23 queries and exactly one autonomous-contract flag. Receipts: `eval_out/opencode_rlm_all9b_autonomous_random15_20260908/ROOT_VALIDATION_20260908.json` and `REMOTE_STAGE_RECEIPT.json`.

The corrected local integration has delivered `332efdb3` in 250.6 seconds, with a saved solver, training verification, and a clean protected-fixture audit. The second task remains active at this observation; this does not establish public accuracy or a runtime improvement. The dashboard now exposes this corrected run under `/api/local9b-autonomous-smoke`, excludes the invalid predecessor, and labels its timing/tokens and training status separately from official public-evaluation scores.

The GH200 nonthinking-compaction experiment is actively generating at concurrency 15. The existing pseudocode/coder and confirmation queue is unchanged. No new Vast instance was rented or started.


## Corrected integration terminal result

The corrected local smoke finished normally (exit 0), with both solvers delivered, training-verified and protocol-clean. Task times were 250.60 and 1361.68 seconds; startup-inclusive wall time was 1374.891 seconds. Both owned services were verified inactive with MainPID=0. This passes the integration gate and preserves large reasoning allowances, but is not a public accuracy or matched speed result. The public bundle remains staged, with queue admission still outstanding. Receipt: `eval_out/opencode_rlm_all9b_autonomous_random15_20260908/LOCAL_INTEGRATION_GATE.json`.


## Public ablation queued after integration

The public autonomous9B run is now **queued**, not generating. The new immutable `bundle_dispatch` preserves the original prepared bundle and changes scheduling/provenance only; the actual generation command still matches the all9B baseline after removing the treatment flag and normalizing run paths/port. Dispatch manifest SHA256 is `558a9ce5be3173bf1ffad063931e4106e5ba71c719d8dcde1c1f3f1ad30f89a0`. Remote controller PID130948 waits for an honest terminal from the existing pseudocode/coder comparison and then checks that the GPU is empty. The live host-only scoring/archival observer is running separately. Receipts: `DISPATCH_BUNDLE_VALIDATION.json`, `DISPATCH_RECEIPT.json`, and `DISPATCH_VERIFIED.json` in the public control directory.

The active compaction run and queued pseudocode/coder experiment were preserved. The unstarted plain-RLM confirmation was deferred because no current efficiency candidate qualifies for confirmation. Its frozen bundle and output remain intact; `DEFERRED.json` records stopping only the idle waiting controller, with no children and no start marker. No successful completion marker was fabricated. A fresh scheduling canary, `opencode_owned_tail_transport_canary_after_autonomous_20260908`, is queued after the autonomous9B run under a separate run ID/output/lock. The old canary waiter is retained as superseded/deferred. Confirmation remains a requirement before promotion, using the selected candidate rather than automatically spending another panel on unqualified plain RLM.
