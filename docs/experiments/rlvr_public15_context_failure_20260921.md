# Untimed public15 serving-context correction

The first untimed checkpoint48 evaluation is not a clean model-quality result.
Its vLLM log repeatedly reports HTTP 400: maximum context 65536, requested
output 32000, prompt at least 33537. Multiple main and repair stages exited
with OpenCode status 1. The matched base run exhibited the same server error.
This establishes a shared serving failure, not checkpoint collapse.

The original queue was stopped after identifying this error; its artifacts
remain unchanged. Replacement queue: `arc-rlvr-public15-untimed-ctx256-20260921`.
Replacement runs use suffix `public15_untimed_ctx256_20260921`.

Only server maximum context changes, from 65536 to 262144. The client retains
65536 context, 32768 output allowance, c15, identical panel and sampling seed,
no task/run wall-clock limit. Extra server capacity accommodates prompt plus
requested generation and avoids the observed rejection boundary. Monitor KV
pressure/preemption rather than assuming equal throughput. Queue order remains
checkpoint48, base, checkpoint12, checkpoint19, checkpoint34.

Acceptance: server starts, correct adapter is routed, generation/tool calls work,
and requests above the former prompt boundary no longer receive context HTTP400.
Do not claim the evaluation fixed until that last condition is observed.

The user confirmed matching historical serving limits. Evidence: opencode_rlm_disjoint30_c16_calibration_20260913.md records a 262144 server limit with 65536 client context and32768 output. The intermediate128k startup was stopped before evaluation; ctx256 is the active replacement. BF16 LoRA remains different from historical NVFP4.
