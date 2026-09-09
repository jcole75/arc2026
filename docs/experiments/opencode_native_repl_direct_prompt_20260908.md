# Direct native REPL prompt ablation — 2026-09-08

The first native-tool diagnostic exposed conflicting interface instructions: the main RLM prompt taught a Bash heredoc before appending the native tool instruction. Early real traces showed no native tool calls. The first completed task did use the persistent REPL through Bash, so native-tool non-use is not equivalent to lack of persistent state. Tool files and permission settings are present; retained real provider tool-definition payloads are unavailable, so absence from the model's advertised tools has not been demonstrated.

The opt-in `--rlm-native-repl-prompt direct` replaces the Bash cell example with an `arc_training_repl` cell example and native state inspection. It leaves Bash available for ordinary coding and verification. Helper budgets, query boundaries, tool implementation, reasoning and autonomous artifact instructions are unchanged. Default `append` retains the prior prompt. Resume/result identity includes the direct mode and example hash.

This is a two-task PUBLIC TRAINING diagnostic, not a public-eval score experiment. Compare against the native appended-prompt arm on the same tasks332efdb3/d4c90558, seed20260910, c2, Qwen3.5-9B Q4_K_M, rootcontext65536/out32768, unchanged helper budgets, fresh model process and startup-inclusive clock. Sequential single-repeat order effects remain. It does not replace the substantive GH200 public-evaluation queue.

Twenty focused tests passed, including preservation of helper/verification text and distinct resume identity. Frozen CLI import, incompatible-mode rejection, tool hashes, task hashes and argv comparison also passed. The actual native tool implementation and safety instruction hashes match the running native arm.

Run root: `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_direct_20260908`.
Queue root: `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_direct_queue_20260908`.
Queue plan SHA256: `49700abe0f68719b30d82ffdbbddb29bce4e4507af5743f3e3a96de3a4d770e0`.
Cell example SHA256: `287980c8c3d739d73c86beb4127a78d49ca026f22686851005398ff923bbf708`.

The finite queue controller PID1049606 was observed alive and waiting for predecessor pair PID1036754. It binds the predecessor command and process start ticks, requires a successful terminal receipt plus process exit, and refuses an integration-invalid predecessor. The model service is absent and no STARTED marker exists for the direct arm at that observation. This is queued, not running inference. It will not alter the current native/control pair.


## Actual dispatch and adoption

After the predecessor pair completed, the direct arm started its own model service at Unix1788909018.9535096, reached readiness in6.134s and launched generator1063548. By Unix1788909173.9760644 both tasks had used the native tool:2successful cell calls for332efdb3 and6for d4c90558. All returned JSON with no error and nonempty output. This establishes actual tool availability/adoption on9B, resolving the previous availability uncertainty for this runtime. It does not establish a speed or accuracy improvement. Frozen run receipts: `LIVE_INFERENCE_RECEIPT.json` and `NATIVE_ADOPTION_RECEIPT.json` in the direct run root.
