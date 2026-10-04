# 27B serving study (started 2026-10-04 10:15 CDT)

Why: on L4x4 our TP=4 NVFP4 vLLM server measured 254–277 tok/s aggregate at c15–16 (Sep 7/13) and ~700 at
c30 (Sep 29, lean loop). At 270 tok/s a 12 h run buys ~140 xhigh attempts for ~340 hidden outputs; the
42–46 band on the leaderboard needs ~1 attempt per output. Throughput is the gap.

## Candidates (artifacts that exist)

| artifact | format | weights | fits TP=1 L4? | kernels on Ada (sm_89) |
|---|---|---|---:|---|
| unsloth/Qwen3.8-27B-NVFP4 (current; Kaggle `sayandeepbhowmick/qwen38-27b-nvfp4`) | NVFP4 | 22.5 GB file (~15 GB active) | yes, little KV | not native (emulated path) |
| RedHatAI/Qwen3.8-27B-INT4 (= Kaggle `jsday96/qwen3-8-27b-awq`, 18.6 GB) | W4A16 int4 g32, compressed-tensors | ~16 GB | yes | Marlin (native, fast) |
| cyankiwi/Qwen3.8-27B-AWQ-INT4 | AWQ int4 | ~16 GB | yes | AWQ-Marlin |
| Qwen/Qwen3.8-27B-FP8 | FP8 W8A8 | ~28 GB | no (TP≥2) | native FP8 |
| unsloth GGUF UD-Q4_K_XL / Q3_K_XL / Q2_K_XL | GGUF | 17.6 / 13.1 / 9.8 GB | yes | llama.cpp CUDA |
| Flash-Next NVFP4 (Kaggle `cihanatak/swift15-flashnext-nvfp4-nonple`, 77 GB) | MoE 3B-active | 77 GB | TP=4 only | unknown; ARC-AGI-2 score unknown |

## Measurements

1. **Speed, real L4 (vast.ai 1×L4, TP=1):** per-replica aggregate tok/s at c1/c4/c8, 64k context, real xhigh
   ARC prompts, for NVFP4, W4A16, AWQ, Q4/Q3/Q2 GGUF; vLLM 0.29 (Kaggle runs 0.27.1 wheels) and llama.cpp.
   TP=1 × 4 replicas is the design the user proposed; TP=2/TP=4 variants need a Kaggle canary afterwards.
2. **Accuracy (GH200, holdout30, direct xhigh 98k ×2):** W4A16 first (download running), then GGUF Q4/Q2 via
   llama.cpp if speed justifies. Reference: NVFP4 18–20/50.
3. **Kaggle canary:** best speed×accuracy candidate at TP=4 c32 and at 4×TP=1 c6.

4. **Layer dropping (deferred):** delete redundant blocks (importance scan, then holdout30 direct arm per
   variant, ~3 h each on the GH200; 56- and 48-layer variants). Only if the serving study leaves us short of
   ~1 attempt per output; long xhigh chains are the first thing pruning breaks.

## Results, single L4 (vast.ai 49883396, vLLM 0.27.1 image, 2026-10-04 10:50 CDT)

| config | result |
|---|---|
| vLLM NVFP4 TP=1 (MarlinNvFp4 weight-only kernel; no bf16 upcast) | **OOM at weight load** on 22 GB usable: weights + bf16 embeddings/MTP + Marlin workspace exceed the card; no TP=1 NVFP4 replica is possible |
| vLLM W4A16 int4 g32 TP=1 (Marlin) | **OOM at weight load** (19 GB on disk incl. bf16 linear-attention layers) |
| llama.cpp Q2_K_XL, 4 slots × 32k | 32.7 tok/s aggregate, 8.2 per stream, TTFT 118 s |
| llama.cpp Q2_K_XL, 8 slots | server failed (memory) |
| llama.cpp Q4_K_XL, 4 slots × 16k | 25.6 tok/s aggregate, 6.4 per stream, TTFT 31 s |

Conclusion: 4 × TP=1 quantized replicas ≈ 100–130 tok/s total, half of the current TP=4 NVFP4 vLLM server
(254–277 at c15–16), and llama.cpp's GDN prefill is very slow. The TP=1 design is closed. Remaining
candidates need ≥2 GPUs: FP8 (native on Ada, 7 GB/GPU at TP=4) and W4A16 Marlin at TP=2/TP=4, c16–c32.
