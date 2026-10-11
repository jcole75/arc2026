# Flash-Next for ARC-AGI-2 on Kaggle: re-assessment (2026-10-11, 14:50 CT)

Trigger: Kaggle discussion 748082, where mikelou1 (rank ~1405) writes that "Qwen3.8FN scored ~25%". No notebook, config,
hardware or token budget is given. In the same thread Hiểu Vy reports 26.81 with the 27B and 8.61 with Flash-Next.
There is no public ARC-2 Flash-Next notebook on Kaggle (kernel search 10-11: none), and the ARC-3 session has never
measured Flash-Next on ARC-2 ("nothing even informal").

## What the model is (GH200 copy, `/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c`)
48 layers (36 gated-delta-net + 12 full attention, interval 4), 512 experts / 10 active + 1 shared, hidden 2560,
vocab 248k, 2 KV heads x 256 head_dim. Checkpoint 186 GB on disk:

| group | dtype | GB |
|---|---|---:|
| per-layer embeddings (PLE, `ple-bf16-*.safetensors`) | bf16 | 105.0 |
| experts | NVFP4 (U8 packed + fp8 scales) | 68.0 |
| experts, unquantized remainder | bf16 | 5.0 |
| linear_attn + self_attn + shared expert + other | bf16 | 7.4 |
| visual / mtp / ple small | bf16 | 1.0 |

GPU-resident weights are therefore ~81 GB (everything but PLE); the PLE tables are streamed from host RAM through a
custom connector (`VLLM_PLE_CPU_OFFLOAD=1`, connector_mrv2.py) and ARC-3 additionally uses `--cpu-offload-gb 16` to
fit a 65k x 10-seq server on the 96 GB GH200 (93 GB used).

## Measured speed (ARC-3 session, 10-11)
- GH200, vLLM, NVFP4, 10 seqs, MTP-3, cpu-offload 16 GB: **~186 tok/s generation average at ~8.8 running** (peaks
  ~550), prompt ~3,400 tok/s. Our 27B NVFP4 on the same GPU: ~700 tok/s at 16 streams.
- RTX PRO 6000 (96 GB, SM120), SGLang fork "Pennyroyal", W4A16 AutoRound + MTP drafter, 10 streams: ~800 tok/s
  aggregate (~80/stream). That GPU is not an ARC-2 submission target.
- No L4 numbers exist from anyone.

## 4xL4 fit (corrects the 10-05 "one 85k context" line)
- Weights: ~77-81 GB NVFP4 non-PLE at TP4 = ~20 GB per 22.5 GB usable L4, leaving ~2-3 GB per GPU for activations,
  CUDA graphs and KV. KV itself is cheap (12 full-attention layers x 2 KV heads x 256 x 2 bytes = 24.6 KB/token in
  bf16 across the TP group, ~113 MB/seq of GDN state), so ~8 GB of KV would be ~300k tokens; the binding limit is
  weight residency plus the 105 GB PLE, which must sit in Kaggle's 188 GB host RAM behind a bespoke offload path
  that has never been run on L4.
- Kernels: NVFP4 GEMM is native only on SM100/SM120; on L4 (SM89) vLLM falls back to weight-only dequant (Marlin
  path), and dfranzen's W4A16 AutoRound build is the alternative. Neither has a public L4 demonstration with PLE
  offload and an MTP drafter.
- Throughput ceiling on L4x4 is below the GH200's 186 tok/s (PCIe instead of NVLink-C2C for the offloaded PLE and
  TP all-reduce). At an optimistic ~75-100 tok/s for ~10 h after NVARC that is ~3M tokens for ~240 tasks, i.e.
  ~12k tokens per task, against the ~10M tokens our 27B pipeline spends on the hidden set now. Flash-Next would have
  to solve more with a quarter of the tokens.

## Our own prior data
- 2026-08-27 GH200 smoke (UD-Q2_K_XL GGUF, llama.cpp, OpenCode agent, holdout30 prefix): 2.5 vs 2.0 points on 4
  matched tasks at 1.8-2.05x the 27B's wall time per task; a Q2 quant, never promoted. Not accuracy evidence either way.
- 2026-10-05 serving study: Flash-Next closed for 4xL4 (fit + kernels + no accuracy number).

## Verdict
Closed again for the Kaggle L4x4 submission: it does not fit with a usable token budget, the serving path is
unproven on L4, and the only accuracy claims are one unsupported 25% against one measured 8.61. The claim does not
change the plan (fp8-KV n24 entry on the 10-12 UTC day; LoRA gates C1b4/C1c on the H100).

What would change the verdict: a public L4x4 notebook that serves it with PLE offload at >150 tok/s, or an eval120
attempt-1 direct-grid measurement showing far more solves per token than the 27B (60/159 outputs at the 100k cap).
Cost of that measurement: the H100 (80 GB) cannot hold the 81 GB GPU-resident weights without offload, so the only
place to run it is the GH200 with ARC-3's existing container (~3-4 h at ~300 tok/s with 10 seqs), which displaces
other GH200 work. Opt-in only; not queued.
