# Native persistent REPL tool — 2026-09-08

The local d4c90558 9B trace used 32 fresh Python/Bash processes and zero persistent REPL cells. A state-ledger-only experiment was rejected before launch because it could not recover state that never existed.

The default-off `--rlm-native-repl-tool` option now exposes `arc_training_repl` directly to OpenCode. It retains the existing training-only namespace, helper limits, root context and reasoning budgets, and native provider prompt. Resume and result identity include tool/instruction hashes. Nested protected fixture paths are checked for symlink traversal and restored before host verification. Native code calls receive the same network/query-inspection audit as Bash Python calls. The opt-in stage process group is terminated on natural exit to release the persistent server.

Native CPU canary succeeded through actual OpenCode and Bubblewrap. The final fixture-audited rerun took 4.677 seconds: two dispatched tool calls retained a marker, tool outputs reached subsequent model requests, and the final response reported it. All 13 protected files remained intact and the workspace was training-only. Evidence: `eval_out/opencode_native_repl_tool_20260908/RECEIPT.json` and sibling request/trace artifacts. This proves transport and persistence, not model adoption or ARC accuracy.

The optional Landlock canary initially failed because of a protected configuration mutation. That restoration issue was fixed, but OpenCode startup still attempted host global configuration/model-catalog access before sending any provider request. Native Landlock transport is not validated. The new comparison therefore uses the verified Bubblewrap route for both arms.

A finite two-arm controller was dispatched at 22:25:30 UTC as `arc-local9b-native-repl-pair-20260908.service`, PID 1028934. Dispatch is not proof of model inference: inspect the per-arm `SERVER_READY.json`, `GENERATOR.json`, live processes and server requests for that evidence.

The frozen pair is recorded at `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_pair_20260908/PAIR_PLAN.json` (SHA256 `5ac9b09164f91cb0ab4123adaa1c874efd15e277c3530d57e74d539a4e2db288`). Its controller SHA256 is `249af06adf002c9d82a7512afd6e1748de16c142694a009ccc8aee3ce033ff83`. It runs the native arm at `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_smoke_20260908`, followed by the disabled control at `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_control_20260908`. The prior Landlock run is contextual evidence, not the timing control.

Both arms use public-training tasks `332efdb3` and `d4c90558`, seed 20260910, the same Qwen3.5-9B Q4_K_M weights, c2, root context 65536/output 32768, autonomous contract and Bubblewrap protocol. Native tool plus its short instruction is the inference treatment; the state ledger remains disabled. Fifteen source files and the full offline tool runtime are frozen and checked before dispatch. The frozen runtime manifest is `43063734273ae35cf4811d3b863f9015bd0b6fe48db534523b5d73894e097872`. Query outputs are absent from both challenge files.

Each arm starts a fresh model server and measures wall time from before that launch. There is no task or run inference timeout. Model readiness has a separately identified 600-second infrastructure timeout. The controller stops its own server on exit and never overwrites an attempted arm. The control follows only after a successful native process exit and an idle GPU. This two-task single-repeat experiment measures integration, adoption and repeated-analysis costs; it cannot demonstrate the public-eval score or runtime goal, and treatment order effects remain.


## Launch environment failure and corrected pair

The first pair's process exits were zero, but both arms failed every task before provider requests with `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`. Both original arm directories and the original pair now contain `KNOWN_INTEGRATION_INVALID.json`. Their completion markers establish process termination only; neither runtime nor accuracy comparisons are valid.

The same minimal Bubblewrap network-namespace command succeeds under the Codex execution profile and fails under the user systemd launch environment. A corrected pair is frozen under the corresponding `_20260908_fixed` directories. It retains the original inference source and model plans, but runs its finite controller as a detached child of the verified Codex environment. The model server remains an individually owned systemd service. No security policy or sandbox settings are relaxed.

The corrected controller checks its launch profile and a CPU Bubblewrap network canary before model startup. Its post-run gate inspects actual nested stage usage and sandbox errors, rather than trusting evaluator exit status. Replay of real receipts confirmed that it accepts the successful historical diagnostic and rejects the failed Bubblewrap attempt. Corrected pair plan SHA256: `954bb91ca852371506e821d505254efb0e6279290149b8e0877e5c2b84c6f359`. Actual GPU inference remains unproven until live request evidence is recorded.


The corrected launch route passed the full native CPU canary in 6.538 seconds with three provider requests, two persistent REPL tool calls, and zero fixture mutations (`eval_out/opencode_native_repl_tool_detached_exec_20260908/RECEIPT.json`, SHA256 `4f6fbf6e78b49576c1e20523fb979192b8a15a889be4beb805ff2f411837eea0`). The corrected pair was dispatched at Unix 1788906760.3920043 as detached PID 1036754. Its `DISPATCH.json` records the launch profile and canary binding. This establishes a working launch route; it does not prove the exact kernel-policy cause of the systemd failure.


Actual inference was verified for the corrected native arm: generator PID 1038766, two occupied llama.cpp slots with increasing decoded-token counts, and completed Bash/read/edit events in both task traces. `LIVE_INFERENCE_RECEIPT.json` in the fixed native root records the 22:35:38 UTC observation. The model became ready 12.250 seconds after its cold-process start. The live dashboard endpoint `/api/local9b-native-repl` reports running, visible, c2, and null official scores. Early traces still favor Bash/fresh Python rather than the native tool; adoption and efficiency remain under evaluation.
