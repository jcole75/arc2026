# Local RTX 3090: Qwen3.5-9B RLM runtime checks

The cached Qwen3.5-9B Q4_K_M model runs on the local 24 GB RTX 3090 through the existing llama.cpp build. No download or installation was needed. These are synthetic runtime checks, not ARC benchmark scores and not a matched comparison with GH200 BF16/NVFP4 serving.

The first server used one 131,072-token slot, Q8 KV cache, full GPU offload, and unrestricted server reasoning budget. A request with 40,025 input tokens and a 32,000-token output allowance completed naturally in 17.46 seconds. A function call and its tool-result continuation also completed naturally. Observed GPU memory was about 8.6 GB.

The actual OpenCode/RLM harness then generated an executable row-reversal solver, passed its training checks, and produced the correct synthetic query prediction in 26.54 seconds. Its reported completed-step usage was 9,618 input plus 1,286 output tokens. No protected fixtures changed. This simple task did not establish effective recursive-helper use or real ARC accuracy.

The initial native attempt failed before inference because Bubblewrap could not configure its network loopback. Its records are preserved as a runtime failure. A fresh attempt using the existing Landlock RLM bridge passed; model context, output allowance, and task were unchanged.

A separate server for the planned local comparison has four slots, each with 131,072-token admission (524,288 total context allocation). Four simultaneous synthetic requests, each exceeding 40,000 input tokens plus the original 32,000-token output allowance, completed naturally. Observed GPU memory was about 16.8 GB. This establishes admission at four concurrent requests, not peak ARC throughput or maximum feasible concurrency.

The local early-delivery comparison uses identical model, hardware, panel, concurrency and candidate capture in both arms. Only the prompt asking for continuous solver updates changes. It remains a public-training implementation experiment; the goal still requires matched public-evaluation score and runtime confirmation. The existing GH200 queue is unchanged.

Artifacts: `/media/jcole75/8T/arc2026-runs/opencode_rlm_qwen35_9b_3090_runtime_smoke_20260908` and `/media/jcole75/8T/arc2026-runs/opencode_rlm_local9b_early_source_pair_training15_20260908`. Before dispatch, the Q4 weight payload, llama-server binary and OpenCode binary were fully SHA-256 hashed and bound into the frozen comparison source bundle. The smoke receipt retains its original weaker identity statement; the comparison has the stronger binding.


The real training15 control dispatched with generator PID 666019, consumer 666016 and proxy 666015 under controller 665998. The pair supervisor is PID 665996. The treatment is queued after successful durable control completion. Both use the same 29-file source snapshot (manifest SHA-256 `26974270b2400d7a17bf993fb1084957b9bd2d8ece98ad8311ad74fb7ab9c39e`), with the prompt flag as the sole treatment difference.

The first root health observation was 105.88 seconds after launch, although the server log reports readiness at 2.83 seconds. Another 438.51 seconds elapsed during engineering checks and wrapper preparation before generation. These delays are retained in the startup-inclusive clock and are not representative automated model startup costs. Compare arm-local curves separately and report the fixed-order warm-cache limitation.
