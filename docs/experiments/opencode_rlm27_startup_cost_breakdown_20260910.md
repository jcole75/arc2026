# GH200 cold startup cost: first-candidate step3 seed10

The terminal run's immutable Docker logs attribute 6.7279 seconds to model loading, 151.44 seconds to compilation, and 201.39 seconds to engine initialization including profiling, KV allocation and warmup. Graph capture alone was 11 seconds; multimodal warmup was 14.398 seconds. These nested times must not be added together. The run's measured readiness was 289.554 seconds within a 994.496-second pipeline.

The backbone compile-range graph (1,32768) took 109.77 seconds; total backbone torch.compile was 140.85 seconds, with a further 10.60 seconds for the MTP head. Cache paths are inside the fresh container under `/root/.cache/vllm`, while the frozen create command mounts model paths read-only and does not bind a persistent compilation cache. This makes repeated cold compilation a concrete overhead source, rather than evidence that loading the model weights takes five minutes.

A future isolated serving experiment can reuse compatible compilation caches with the same model revision, Docker image, hardware and serving shape. Cache reuse is not yet measured and no speedup is claimed. Any cache preparation cost and amortization must be disclosed; compare the usual strong baseline and candidate with the same cache allowance. Keep model startup charged in both arms. This is separate from the current algorithm comparison and does not justify shortening a task's reasoning allowance or treating a cold/warm comparison as a solver gain.

Actual four-L4 startup must be measured separately; GH200 caches are not presumed portable to L4. Eager execution is not the first planned change because it can change steady inference speed, and graph capture accounts for only a small part of the observed startup.

Evidence: `eval_out/opencode_rlm27_first_candidate_step3_halfbudget_random15_20260910/SERVER_STARTUP_HEAD.txt`, `SERVER_STARTUP_EXCERPT.txt`, and the archived `text/STARTUP_STATUS.json`. Logs were read after that container terminated; no active server was modified.
