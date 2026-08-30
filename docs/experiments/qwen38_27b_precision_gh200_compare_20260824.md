# Qwen3.8-27B precision comparison on GH200 (2026-08-24)

## Conclusion

On this five-task ARC-1.5 sample, the official Unsloth FP8 model was the best GH200 deployment tradeoff. It matched the current Unsloth GGUF control at 2/5 exact while sustaining 174.4 completion tokens/s instead of 124.1 tokens/s. The official Unsloth NVFP4 model was fastest at 195.4 completion tokens/s, but it scored only 1/5 and four tasks exhausted a 24,576-token turn without calling a tool or committing an answer.

NVFP4 did not run natively on the Hopper-class GH200. vLLM selected `MarlinNvFp4LinearKernel` and explicitly reported weight-only FP4 compression because the GPU lacks native FP4 compute. The result is therefore a Hopper fallback test, not a prediction of Blackwell NVFP4 performance.

## Matched protocol

- Host: one NVIDIA GH200, SM90, about 96 GiB HBM.
- Fixed tasks: `task_11`, `task_20`, `task_21`, `task_24`, `task_34` (the first five of the ARC-1.5 hard-10 set).
- Evaluator: `scripts/eval_qwen38_27b_arc15_hard10_inspect_fast.py`.
- AIRV4 views: identity, rot90, rot180, rot270.
- Reasoning effort: xhigh; intermediate reasoning budget: 16,384; final budget: 0.
- Maximum response tokens: 24,576; maximum tool rounds: 12; one serial worker.
- Tool protocol: persistent `run_python` session plus host-side `commit_candidate()`.
- Speculative decoding: MTP with two speculative tokens for all three arms.
- vLLM arms: vLLM 0.27.1, 49,152-token model context, one sequence, 32,768 batched tokens, explicit 8 GiB KV allocation, prefix caching, text-only mode.
- GGUF arm: llama.cpp commit `9731ad3f29da96f588711a0d1eb08cf210721e16`, CUDA architecture 90, 49,152-token context, Q8 K/V cache, flash attention, one slot.

Server startup and model download time were excluded from evaluation elapsed time.

## Results

| Arm | Exact | Solved tasks | Tasks using tools | Completion tokens | Completion tok/s | Eval elapsed | Idle HBM | Peak eval HBM |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Unsloth GGUF UD-Q4_K_XL, llama.cpp | 2/5 | 11, 20 | 5/5 | 326,539 | 124.1 | 2,631.5 s | 19,452 MiB | 19,488 MiB |
| Unsloth NVFP4, vLLM Marlin fallback | 1/5 | 11 | 1/5 | 166,222 | 195.4 | 850.9 s | 32,486 MiB | 33,288 MiB |
| Unsloth FP8, vLLM native FP8 | 2/5 | 24, 34 | 4/5 | 183,739 | 174.4 | 1,053.4 s | 39,872 MiB | 40,990 MiB |

`Completion tok/s` is total completion tokens divided by summed task wall time, so it includes prompt/tool round-trip overhead. Backend logs independently showed 126.2 token/s token-weighted decode for GGUF, median 196.0 token/s for NVFP4, and median 175.4 token/s for FP8.

Relative to GGUF, FP8 produced completion tokens 40.6% faster and completed the whole run 2.50x sooner, while using 21,502 MiB more peak HBM. Relative to NVFP4, FP8 was 10.7% slower by aggregate completion throughput and used 7,702 MiB more peak HBM, but it used tools on four tasks rather than one and produced one additional exact answer.

### Task-level results

| Task | GGUF | NVFP4 | FP8 |
|---|---|---|---|
| 11 | hit; 414.1 s; 51,191 tok; 6 tools | hit; 358.6 s; 67,918 tok; 5 tools | miss; 141.8 s; 24,576 tok; 0 tools |
| 20 | hit; 321.6 s; 40,708 tok; 4 tools | miss; 122.1 s; 24,576 tok; 0 tools | miss; 235.3 s; 42,204 tok; 1 tool |
| 21 | miss; 1,064.6 s; 130,723 tok; 14 tool calls | miss; 124.1 s; 24,576 tok; 0 tools | miss; 276.2 s; 46,710 tok; 1 tool |
| 24 | miss; 596.2 s; 74,640 tok; 12 tools | miss; 122.2 s; 24,576 tok; 0 tools | hit; 206.7 s; 36,213 tok; 6 tools |
| 34 | miss; 235.0 s; 29,277 tok; 12 tools | miss; 123.9 s; 24,576 tok; 0 tools | hit; 193.4 s; 34,036 tok; 5 tools |

The solved-task sets differ substantially, so a single stochastic five-task run is not enough to rank model quality confidently. It is enough to identify the NVFP4 protocol failure: four of five NVFP4 tasks ended at the length limit with no tool call or candidate.

## Model provenance and storage

| Arm | Hugging Face revision | Weight bytes | Runtime model state |
|---|---|---:|---:|
| GGUF UD-Q4_K_XL | `4ca720788d1e01f1bff70c033e0d0028fd02e502` | 17,559,178,144 | included in 19,452 MiB idle process HBM |
| NVFP4 | `7d6f8d4d72f56b92b3cdbf22f156b90e1bab0108` | 23,417,592,488 | 21.26 GiB reported by vLLM |
| FP8 | `d51e38f6f2b5877bb91e06ba231e41ffc63bde6f` | 30,866,866,928 | 28.12 GiB reported by vLLM |

The tested GGUF has SHA-256 `3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e`.

The older local file at `/media/jcole75/8T/arc2026-models/qwen38/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf` is not byte-identical: it is 17,923,394,624 bytes with SHA-256 `bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372`. The historical AIRV4 result used that older local artifact and solved four of these first five tasks. Consequently, the current 2/5 GGUF run should be treated as the current official-repository control, not a deterministic reproduction of the older local checkpoint.

Cold server startup was about 36.5 seconds for GGUF, 204 seconds for NVFP4, and 315 seconds for FP8. The vLLM times include compilation/autotuning; FP8 alone spent about 113 seconds in first-run DeepGEMM warmup, so these startup numbers should not be generalized to a warmed persistent deployment.

## Artifacts

Local result root:

`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_nvfp4_compare_20260824`

Each arm has a summary JSON, item JSON, HTML report, plain session log, JSONL session trace, run log, and start/end epoch files. The `remote_logs/` directory contains the three GPU telemetry CSVs, vLLM logs, llama.cpp logs, and the SM90 build log.

Remote model/log root retained on GH200 shared storage:

`/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824`

The comparison server, telemetry samplers, and local SSH tunnel were stopped after collection. The other GH200's independent DRM runner was not stopped or modified.

## Recommended follow-up

Use FP8 for the next GH200 ARC run. Repeat the same five tasks for at least three seeds or run the full hard-10 before making a quality claim. For NVFP4, defer quality conclusions until a native Blackwell run; on GH200 it is attractive for speed and memory only if the no-tool/length-limit behavior can be eliminated with a controlled prompt or decoding ablation.

## Capacity-optimized follow-up

The requested larger-context/output retry sweep is complete and documented in `qwen38_27b_capacity_optimized_gh200_20260824.md`. FP8 recovered task 11 and GGUF recovered task 24, producing adaptive two-pass results of 3/5 for each. NVFP4 recovered none of its four failures and remained 1/5.
