# Qwen3.8-27B capacity-optimized GH200 reruns (2026-08-24)

## Conclusion

Increasing context/output limits helped FP8 and GGUF, but not NVFP4. An adaptive two-pass policy recovered one additional task for FP8 and one for GGUF, moving both from 2/5 to 3/5 across the fixed first-five ARC-1.5 hard tasks. NVFP4 remained 1/5.

These are retry-augmented results, not single-pass scores. The original matched-budget five-task results remain the controlled speed/quality comparison.

## Protocol

The first pass used the matched validator-4 protocol documented in `qwen38_27b_precision_gh200_compare_20260824.md`: 49,152 context, 24,576 maximum output tokens, 16,384 intermediate reasoning budget, zero-token final synthesis, 12 tool rounds, one serial worker, and MTP-2.

Only failed tasks selected by the announced retry policy were rerun:

- NVFP4: all four first-pass length failures (`task_20`, `task_21`, `task_24`, `task_34`) at 131,072 context and 65,536 maximum output tokens.
- FP8: the two first-pass length failures (`task_11`, `task_21`) at 98,304 context and 49,152 maximum output tokens. `task_20` was not retried because its first pass ended with `stop`, not `length`.
- GGUF: all three first-pass misses (`task_21`, `task_24`, `task_34`) at 131,072 context and 65,536 maximum output tokens. These were tool-round-limited rather than per-turn length failures, so this arm primarily tests larger retained conversation context.

All other evaluator settings remained fixed.

## Retry results

| Arm | Retried | Retry exact | Recovered | Retry completion tokens | Retry elapsed | Completion tok/s | Idle HBM | Peak HBM |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| NVFP4, ctx131k/max65k | 4 | 0/4 | none | 168,987 | 863.9 s | 195.7 | 32,523 MiB | 33,325 MiB |
| FP8, ctx98k/max49k | 2 | 1/2 | task 11 | 277,043 | 1,605.1 s | 172.6 | 39,751 MiB | 41,029 MiB |
| GGUF, ctx131k/max65k | 3 | 1/3 | task 24 | 236,426 | 1,928.0 s | 122.7 | 22,979 MiB | 23,015 MiB |

The fixed 8 GiB vLLM KV allocation exposed 214,734 tokens of capacity for NVFP4 and 112,139 tokens for FP8. Consequently, increasing vLLM context did not materially increase observed HBM. GGUF's larger Q8 K/V context increased idle HBM from 19,452 MiB to 22,979 MiB, still leaving most of the GH200 free.

### Task details

| Arm/task | Result | Completion tokens | Time | Tool calls | Finish |
|---|---|---:|---:|---:|---|
| NVFP4 task 20 | miss | 49,129 | 251.1 s | 0 | stop |
| NVFP4 task 21 | miss | 33,418 | 170.9 s | 0 | stop |
| NVFP4 task 24 | miss | 39,568 | 200.8 s | 0 | stop |
| NVFP4 task 34 | miss | 46,872 | 240.9 s | 0 | stop |
| FP8 task 11 | **hit** | 141,838 | 815.6 s | 10 | tool_calls |
| FP8 task 21 | miss | 135,205 | 789.5 s | 4 | stop |
| GGUF task 21 | miss | 159,120 | 1,304.4 s | 14 | tool_calls |
| GGUF task 24 | **hit** | 48,029 | 387.1 s | 12 | tool_calls |
| GGUF task 34 | miss | 29,277 | 236.0 s | 12 | tool_calls |

NVFP4's four tasks all self-stopped below 65,536 tokens without a single tool call. The old ceiling was therefore not the cause of its failure.

FP8's extra budget directly changed both length failures. Task 11 called its first tool after 29,476 tokens and ultimately solved exactly. On task 21, the second turn called a tool after 29,025 tokens instead of ending at the old 24,576-token limit, but the later search still failed.

GGUF task 24 did not need a turn longer than the old limit. Its trace diverged after round 6 and committed the correct grid at round 12. The larger retained context is a plausible cause, but a single rerun cannot exclude backend nondeterminism. Tasks 21 and 34 remained wrong; task 34 reproduced the old trace nearly token-for-token.

## Adaptive two-pass totals

| Arm | First-pass exact | Recovered | Adaptive exact | Total completion tokens | Total elapsed |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 1/5 | 0 | 1/5 | 335,209 | 1,714.9 s (28.6 min) |
| FP8 | 2/5 | 1 | 3/5 | 460,782 | 2,658.5 s (44.3 min) |
| GGUF | 2/5 | 1 | 3/5 | 562,965 | 4,559.4 s (76.0 min) |

The adaptive score counts a task as solved if either the controlled first pass or its eligible capacity retry was exact. It includes the compute cost of both passes.

## Recommended deployment policy

- FP8: serve at 98,304 context because it costs essentially no additional observed HBM with the fixed KV allocation. Start each task at 24,576 output tokens; retry at 49,152 only when the first pass ends with `length` and no committed candidate. This recovered one of two eligible failures.
- GGUF: 131,072 context is inexpensive in HBM and recovered one task, so it is reasonable as the default context. Keep the normal per-turn ceiling at 24,576 because none of the GGUF retries needed more; spend extra compute through targeted retries, not universally larger turns.
- NVFP4 on GH200: do not escalate token budgets. The larger budget produced more uncommitted text and zero recoveries. Revisit only on native Blackwell hardware or after a controlled tool-behavior intervention.

## Artifacts

Local root:

`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_nvfp4_compare_20260824/capacity_optimized`

The directory contains summary JSON, item JSON, HTML, session text/JSONL, run logs, checkpoint files, epoch markers, and `remote_logs/` telemetry/server logs for all three arms.

Remote retained root:

`/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/capacity_optimized`

All capacity-test model servers, telemetry samplers, and the local SSH tunnel were stopped after collection. The other GH200's independent DRM runner was not modified.

## Sampling-corrected follow-up

The later sampling audit found that this evaluator was explicitly requesting
greedy decoding despite Qwen3.8's recommended thinking-mode sampler. A
corrected single-rollout retry recovered three of these four NVFP4 failures,
and a full-five single-rollout run scored 3/5 in 45:13.73. Its host validator
used multiple geometric transforms, but these were not independent AIRV model
rollouts. See `qwen38_27b_nvfp4_sampling_airv8_gh200_20260824.md`. Therefore,
the negative NVFP4 conclusion above applies to the greedy protocol, not to
corrected NVFP4 inference.

## Real AIRV8 follow-up

A later corrected run used eight independent transformed model rollouts per
task, inverse mapping, and canonical voting. It scored 2/5 top-1 and top-2 on
the fixed five tasks in 1,368.13 seconds with eight-way concurrency. See
`qwen38_27b_nvfp4_real_airv8_gh200_20260824.md`. This is the only genuine
Qwen3.8 NVFP4 AIRV8 result from this comparison campaign.
