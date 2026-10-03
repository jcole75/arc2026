# Active checkpoint48 settings audit — 2026-09-22

Inspected live forwarded HTTP requests, workspace opencode.json, frozen evaluator code, tokenizer template and server logs for arc2_rlvr_checkpoint_48_public15_untimed_nostep_ctx256_20260921.

Confirmed:
- Forwarded solver and compaction requests route to checkpoint_48, not base.
- Root thinking defaults ON in the reference tokenizer template. Latest 30 completed response captures contained 594437 reasoning characters and 135 tool-call delta chunks; actual reasoning/tool generation is present.
- Client context/output 65536/32768; actual HTTP max_tokens=32000. Server admission limit 262144. No HTTP400 or traceback observed.
- User-authorized no task/run deadline and unchanged-solver guard=0. Other safeguards (repetition detection, per-tool execution limits) remain.
- Rescue thinking OFF as in historical policy; context manager restores config before first_candidate_thinking_repair. Repair is unbounded by steps/time and stops on training pass. This path requires rescue to capture a candidate: an empty/refusal rescue can bypass repair.
- Current weights BF16 + checkpoint adapter, not historical NVFP4. Concurrency15; latest memory telemetry reached99.7% KV with1–2 requests waiting, so batch saturation affects latency. No preemption messages observed in scanned log.
- Sampling request supplies seed2026092101 but omits temperature/top_p/top_k/repetition_penalty. Server uses --generation-config vllm. Exact historical sampling parity is NOT established; xhigh CLI is not an explicit HTTP reasoning budget (reasoning_effort omitted).
- 36 compaction requests among336 captured requests at audit snapshot. Compaction explicitly disables thinking but inherits32000 max_tokens. This is a ceiling, not evidence it consumes that many tokens each time. Repeated compaction/reinspection remains a potential efficiency issue.

No live configuration was changed. This is a diagnostic evaluation, not a historically matched speed comparison. Quantization, removed initial guard, absence of outer clock, and sampling parity must be accounted for before attributing differences to training.
