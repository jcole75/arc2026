# 4xL4 RLM next-test readiness — 2026-09-08

This is a read-only synthesis for the next funded 4xL4 experiment. The saved joint-stop
snapshot records both owned instances stopped and zero account credit in
[/home/jcole75/arc2026/eval_out/vast_l4_joint_stop_20260908/API_STATUS.json](/home/jcole75/arc2026/eval_out/vast_l4_joint_stop_20260908/API_STATUS.json).
This is historical lifecycle evidence, not a live account-balance check. The September 8 spend already exceeded the user's roughly $5/day budget; no new rental is authorized by this note.

The 4xL4 Qwen3.8-27B NVFP4 runtime has a usable server-level proof. The final
native-tools control recorded HTTP health and model readiness, TP4, MTP2,
`max_model_len=262144`, `max_num_seqs=15`, and 8 GiB KV allocation per GPU in
[/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_native_tools_verified_20260908/SERVER_READY.json](/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_native_tools_verified_20260908/SERVER_READY.json).
Measured cold server readiness was 240.06 seconds from the fresh run origin.

Native OpenCode and the Landlock RLM bridge are policy-ready on the same 4xL4
host. The model-free canary passed actual OpenCode plus REPL/helper routing,
Landlock ABI 4, direct-upstream denial, host-budget-file denial, and protected
configuration restoration. It issued zero model requests, so it proves the
isolation path rather than model-backed RLM execution. Evidence is in
[/home/jcole75/arc2026/eval_out/opencode_l4_rlm_landlock_native_canary_20260908/RECEIPT_V2.json](/home/jcole75/arc2026/eval_out/opencode_l4_rlm_landlock_native_canary_20260908/RECEIPT_V2.json).

The completed 4xL4 native-tools original control is a **completed throughput
reference under an explicit stage budget**, not a natural-completion or
uncensored throughput result. Its final host checkpoint covers 15 task groups
and 23 queries in 2,291.66 seconds startup-inclusive, with one top-1/top-2
point on the fixed random15 panel. The binding and censoring details are in
[/home/jcole75/arc2026/docs/experiments/opencode_l4_original_random15_censoring_receipt_20260908.json](/home/jcole75/arc2026/docs/experiments/opencode_l4_original_random15_censoring_receipt_20260908.json).

The records explicitly set `stage_timeout=1200` and `no_task_timeout=false`.
Every one of the 15 task groups contains at least one timed-out model stage;
14 groups never wrote a source, while only one wrote and training-verified a
source. The 15/15 task and 23/23 query checkpoint therefore proves durable
host-side coverage through the censored fallback pipeline. It does not measure
how long the model would naturally take to finish the panel. The score is a
censored quality snapshot, and the 2,291.66-second clock must not be compared
as an uncapped control against GH200 runs. Its token accounting is also marked
incomplete. The final checkpoint and score are in
[/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_native_tools_verified_20260908/prediction_checkpoints_clockcorrected_20260908/3b96fc1f862ddbb5f912729bd3717797ce96297e1e39216923c8a0d1869bee06.receipt.json](/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_native_tools_verified_20260908/prediction_checkpoints_clockcorrected_20260908/3b96fc1f862ddbb5f912729bd3717797ce96297e1e39216923c8a0d1869bee06.receipt.json).
The earlier 1,380-second run with zero completed tasks should remain an
infrastructure/startup failure, not a quality or throughput control.

The smallest decisive next test is a three-task, training-only **27B RLM
end-to-end canary** on the same TP4 server profile. Use a newly frozen subset
of the existing label-safe training panel, the same native OpenCode binary,
Landlock bridge, host-only helper budget, seed `20260909`, root context 65536,
and output allowance 32768; include no query labels or query-output feedback.
Require each task to reach a natural native termination, save a
non-stub solver, execute the immutable training verifier, record helper request/response usage, and
publish an immutable host checkpoint. Record training success separately: a coherent wrong solver is a model-quality failure, not an infrastructure failure. Keep server startup separate from model
generation and retain the startup-inclusive clock; do not add a per-task
timeout that would censor the diagnostic.

This canary answers the unresolved practical question: whether the real
27B model can traverse the already-proven RLM isolation path and complete a
training-verifier cycle on 4xL4. A clean runtime pass permits an actual public15 comparison, but does not by itself justify promoting plain RLM. Select the most efficient GH200 candidate with encouraging score-per-hour evidence, then freeze a matched L4 public15 test against the original control's server settings and seed. If it fails, classify the failure by admission, helper transport,
native tool delivery, or natural model termination before spending another
full panel.

Two portability gaps remain outside this test. The Kaggle L4 image has no
vLLM, FlashInfer, compressed-tensors, or OpenCode runtime, so the Vast result
does not establish Kaggle deployability; see
[/home/jcole75/arc2026/docs/experiments/opencode_l4_kaggle_portability_20260907.md](/home/jcole75/arc2026/docs/experiments/opencode_l4_kaggle_portability_20260907.md).
Also, the available 9B repaired 131072-context plan proves long-input
admission and native-tool readiness but was not dispatched, so it supplies no
completed 9B throughput comparison for the 4xL4 decision.
