# Flash-Next on 4×L4 (SM89): serving notes from the ARC-3 session, 2026-10-14 02:30 CT
(For the C19 vast run and any later Kaggle port.)
- Pennyroyal (ARC-3's SGLang fork) gains come from SM120-only GEMM paths (SGLANG_ENABLE_SM120_LOWM_BF16_GEMM, lowm FP8
  weight / MXFP8 switches, FlashInfer linear backend). On SM89 expect stock SGLang behaviour; stock SGLang or vLLM is
  the safer base on L4.
- Intel W4A16 AutoRound checkpoint: load with `--quantization auto-round` (auto_gptq packing, sym, g128); on SM89 this
  should route to Marlin W4A16 including the MoE experts. No SM89 measurement exists anywhere.
- Kaggle launcher flags ARC-3 uses (RTX PRO 6000): CTX (116+12+8)k, MAXREQ 10, chunked prefill 8192, max prefill
  16384, FP8 e4m3 KV, SSM state bf16, MAMBA_RADIX extra_buffer, GDN_MTP_CACHE_MODE none (RecoverSSM), MTP 3 steps with
  the albucino int4 drafter (own config), FR-Spec 64k draft vocab. Example: /home/jcole75/arc3-local-runs/
  franzen-fork-20261001/next/expbreak-dprime-demo/candidate/*.ipynb (launcher CFG cell).
- PLE: on Kaggle the BF16 PLE stays in host RAM (PREFETCH_CHECKPOINTS / DROP_CACHE settings); albucino publishes an
  FP8-PLE variant that halves it. On vLLM: ARC-3's connector_mrv2.py with VLLM_PLE_CPU_OFFLOAD=1 (copy approved;
  Jack's work product, stays inside his projects).
- Traps: (a) a stale CUDA driver cache under $SGLANG_CACHE_DIR/nv across SGLang versions produced garbage once —
  wipe per environment; (b) unsloth NVFP4 needs vLLM ≥ 0.25; (c) at TP4 the drafter's TP/quant must match the target.
- Memory: W4A16 experts ~60–70 GB total before KV → ~15–18 GB per L4 plus KV; PLE must stay in host RAM.
