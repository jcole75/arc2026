# DiffusionGemma code-generation batch sizing, GH200

The frozen [benchmark receipt](</media/jcole75/8T/arc2026-runs/diffusiongemma-code-batch-benchmark-20260913/benchmark/BENCHMARK.json>) has SHA-256 `67dc0a8bb1f20e5bfb9c68f0e44d598208aad4c8147f9d7d50df8fd79e72b46c`, matching the remote completed run `opencode_diffusiongemma_code_batch_benchmark_20260913`. The same base model, original four-epoch code adapter, 64 denoising steps, 256 output tokens, and code-search prompt builder were used for all trials. The two input-only ARC-1 evaluation prompts were 728 and 1,676 tokens. Each case had one warmup and three timed generations; throughput below is batch size divided by the median timed batch duration. The device reported 94.5 GiB GPU memory.

| Batch | 728-token samples/s | 1,676-token samples/s | Long-prompt peak GiB | Result |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.950 | 0.677 | 50.8 | Pass |
| 2 | 1.414 | 0.797 | 53.4 | Pass |
| 4 | 1.266 | 0.917 | 58.6 | Pass |
| 8 | 1.944 | **1.426** | 68.9 | Pass; selected |
| 12 | 1.463 | 1.317 | 79.3 | Pass |
| 16 | 1.534 | — | — | OOM on long prompt |

**Batch 8 is the best measured feasible setting**, giving 2.11× batch-1 throughput on the long prompt and leaving about 25.6 GiB physical GPU capacity unused. The sweep stopped at batch 16 after its long-prompt out-of-memory failure; planned larger batches were not measured. Intermediate sizes such as 9–11 were not tested, so this is not a proof of the global optimum. Timings at batch 8 varied substantially across the three long-prompt trials (6.360, 3.150, 5.611 seconds); compare actual end-to-end candidate and training-verified program throughput during the 256-sample run before treating a small throughput difference as meaningful.

The expanded 847-row verified code SFT was dispatched after this benchmark. Its queued source-disjoint ARC-1 eval15 search will use the selected batch 8 and generate 256 candidates per task. The no-TTT ARC-2 smoke remains paused; this batch result says nothing about ARC-2 solve rate or the main 40% goal.
