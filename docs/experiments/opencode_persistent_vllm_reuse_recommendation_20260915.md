# Persistent vLLM reuse recommendation

Observed on the same GH200 Qwen3.8-27B NVFP4/vLLM configuration:

| Run | STARTED to READY |
|---|---:|
| seed19 all-multi treatment | 290.837 s |
| seed19 challenge control | 294.723 s |
| attempt-2 pilot v4 | 292.618 s |

Median startup is **292.618 seconds (4.877 minutes)**. The current controller creates a fresh Docker container and stops it after every arm, so its container-local torch-compile cache is discarded between otherwise compatible runs. The current v4 server log attributes about 142.55 seconds to the main torch compile, 22.68 seconds to profiling/warmup, and 10.06 seconds to the MTP head compile, in addition to process/model initialization.

This consumes about 16.3% of a 30-minute experiment and 8.1% of a one-hour experiment. It should remain charged in historical results. For future compatible runs, one identity-checked server owner should keep the exact model/image/command alive and lease it serially to isolated experiment controllers. Each evaluation still needs a fresh run root, capture proxy, seed, scratch tree, output journal, cutoff, and cleanup receipt. The server lease must reject a mismatched image, model path, quantization, context limit, batching, KV-cache, speculative settings, or an overlapping client.

This optimization affects experimental throughput strongly and a 12-hour competition run only modestly because competition startup occurs once. Validate it with a no-inference cached restart smoke followed by one matched short run; do not retroactively subtract startup from historical charged clocks.
