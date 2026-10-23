# 27B serving levers (4x L4, vLLM 0.30), 22-Oct, from the 27B throughput-lever session

Worktree: D:\codex-work\arc2-vllm-wt-serve27 (branch son/serve27-levers, from 8083f79, uncommitted). Arms are in its
jobs/eval27/arms.json. Bench job: jobs/serve27 (fixed-shape decode + torch profile). Steady-state scorer:
jobs/serve27/steady.py <download dir>, which prints steady (minute 20 to end) and whole (minute 5 to end) tok/s.

## Facts that change plans
- **The KV cache is already FP8.** `--kv-cache-dtype auto` resolves to float8_e4m3fn from the checkpoint's quant
  config: 1,024 B/token/GPU = 2 KV heads x 256 x (K,V) at 1 byte. FA2 refuses it on sm89 ("FP8 KV cache requires FA3").
  So "FP8 KV" is not a lever. 4-bit KV is ~1.9x the tokens, not 4x.
- **Hybrid block = one mamba-state page** (~1,624,108 B per layer). Block = 16 x ceil(page / (16 x bytes per token)):
  FP8 today 1600; INT4 per-token-head (528 B) 3088; TurboQuant 4-bit (524 B) 3104; TurboQuant k8v4 (776 B) 2096.
  `--prefix-cache-retention-interval` must be a multiple of the block or the server refuses to start.
- Blocks per lane = ceil(depth / block) + 3 GDN-state blocks. Pool = 789 blocks at the fixed 11 GiB and 986 blocks at
  util 0.94 + cumem. At ~50k depth: ~22 lanes today, ~39 with 4-bit, ~49 with 4-bit + util 0.94.
- `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` does nothing on the box: flashinfer-python 0.6.18.post1 has no
  PcieIpcAllReduceWorkspace, so it falls back to NCCL.
- Async scheduling stays on with MTP. FlashInfer + MTP forces PIECEWISE CUDA graphs (GPU idle 11% of the step).
- The model samples with temperature 1.0, top_k 20, top_p 0.95 (generation_config). Under that sampling the new
  ARC2_LOGITS_TOPK plugin (gather each rank's top-64 instead of the full vocab) should be exact.

## sb1 bench (Jack's 16-lane flags, 16 lanes at 2.5k-36k depth from the acc30 traces, 150-s window)
| arm | tok/s | ms/step | note |
|---|---|---|---|
| base | 387.6 | 93.1 | |
| base#2 | 390.3 | 93.2 | noise ~0.7% |
| pb_ar_pcie | 390.4 | 92.6 | PCIe IPC not in this FlashInfer; still NCCL |
| pb_attn_triton | 338.9 | 105.6 | full graphs (busy 99%) but attention 32.5 vs 14.2 ms |
| pb_attn_fa | - | - | FA2 rejects FP8 KV on sm89 |
| pb_kvmax2 | 393.6 | 92.6 | pool 1,577,332 vs 1,263,057 tokens (+25%); 22.5 of 23 GB in use |
Base profile, ms per step (span 100, GPU busy 88.6%): comm 33.0, FP8 CUTLASS GEMMs 17.4, attention 14.2,
NVFP4 Marlin 11.7, GDN 6.6, lm_head-size GEMMs 4.4, sampling 0.5.

## Steady state of existing runs (minutes 20-90)
- l4_full_n32_ret (20-Oct): 341.4 steady / 372.8 whole; 25 of 32 lanes running, 7 waiting, KV 97.7%, prefix hits 1.5%.
- l4_full_n16 (20-Oct): 295.7 steady / 308.4 whole.

## Eval120 results, 22-Oct protocol (client = lanes + 1)
| arm | steady tok/s, min 20-90 | min 20-54 | lanes running / waiting | KV | solved |
|---|---|---|---|---|---|
| n32ret_oa33 (control) | 321.9 | 363.4 | 24.6 / 8.4 | 97.8% | 20 in 90 min |
| n32ret_kvmax (lossless) | 348.1 (+8.1%) | 373.8 | 30.1 / 2.9 | 94.8% | 20 in 90 min |
| n32ret_logits_topk (client 32) | 328.5 | - | 24.3 / 7.7 | 97.8% | 22 in 90 min |
| n40_kv_int4 (partial, 54 min) | - | 380.6 (+4.7%) | 40 / 1 | 75% | 6 by min 54 |
| n48_kv_int4 (partial, 59 min) | - | 420.9 (+15.8%) | 48 / 1 | 86% | 8 by min 54 (control 5) |
| n48_kv_tq4 | BROKEN | (~700, junk) | 47.5 | 94% | 0 of 36 outputs parsed; MTP acceptance 2.93; 3.6 chars/token |
| n40_kv_int4 (full 90 min) | 333.4 (+3.6%) | 398.8 at min 20-45 | 40 / 1 | 82% | 15 of 19 answered (fewer finish at 40 lanes) |
| n56_kv_int4 (45 min) | - | 476.9 at min 20-45 (control 388.2) | 55.4 / 1.6 | 93.7% | - |
| n32ret_tb61k (budget forcing) | 289.9 (-10%) | - | 24.1 / 8.9 | 97.5% | 18 |
| n32kvmax_pause (Son's pause-in-place) | 335.1 (-3.7% vs kvmax 348.1) | - | 28.8 / 4.2 | 95.5% | 18; 5 preemptions vs 55; 564 pauses (median 1.8 s); admission held 6,717 steps |
INT4 at depth: Triton attention costs more per token than FlashInfer on FP8, so the 40-lane run fades late (500 -> 252 tok/s
slices). One CUDA illegal memory access in qwen_gdn_attention_core (n48 INT4, attempt 3, 2 min in); not seen again.
Pause-in-place on the 27B: stock preemption is cheap (32 GB host tier + retention 1600), so held admissions cost more
than the avoided preemptions save. Plugin: plugins/arc2_patches/arc2_patches/pause_in_place.py (ARC2_PAUSE_IN_PLACE),
ported from the FN lever session, plus a connector_breaks counter (0 in this run).
TurboQuant (turboquant_4bit_nc) produces junk in this stack (FP8-KV checkpoint + hybrid + MTP + prefix cache); do not use.
Spot preemptions in northamerica-northeast2 restart 90-min arms from scratch; `download --partial` recovers each
attempt's metrics/records/submission (s0/attempts/aN/working).

## Boxes out (90-min eval120 speed unless noted)
n32ret control, n32ret_logits_topk, n32ret_kvmax (lossless), n40_kv_int4, n48_kv_int4, n48_kv_tq4, and acc30 for
n48_kv_int4 and n48_kv_tq4.

## FINAL (22-Oct evening): ranked levers, eval120, Jack's client, lanes + 1 in flight
Steady = tok/s from minute 20 to the cut; same-day control n32ret_oa33 = 321.9 steady / 357.1 whole / 20 solved.
| rank | lever (arm) | kind | steady tok/s | vs control | solved | verdict |
|---|---|---|---|---|---|---|
| 1 | bigger KV pool: util 0.94 + --enable-cumem-allocator + expandable_segments (n32ret_kvmax) | lossless config | 348.1 (90 min); 306.4 over 180 min | +8.1% | 20 of 32 (180 min: 34 of 56) | KEEP: pool 1.26M -> 1.53M tokens, 30 vs 25 lanes running |
| 2 | logits top-64 gather (n32ret_logits_topk, plugin ARC2_LOGITS_TOPK) | exact under top_k 20 | 328.5 (client 32) | +2.1% (noise) | 22 | optional; 200/200 self-checks exact; untested with #1 |
| 3 | INT4 KV, Triton attention (n40/n48/n56_kv_int4) | LOSSY | n40 full: 333.4 (+3.6%); n48 min 20-54 +15.8%; n56 min 20-45 +22.8% | early windows only above 40 lanes | n40: 15 of 19 | NOT YET: fades at depth, one GDN illegal-memory crash, fewer outputs finish |
| - | pause in place, strict / relaxed (Son's design) | lossless | 335.1 / 345.3 (32 lanes); 355.9 (40, relaxed) | ~0 | 18 / 16 / 16 | CLOSED: 5-12 fallbacks vs 55 preemptions, no speed; relaxed never admitted |
| - | budget forcing 61,440 (n32ret_tb61k) | lossy | 289.9 | -10% | 18 | CLOSED |
| - | TurboQuant 4-bit KV | lossy | junk output (0 of 36 parsed) | - | - | BROKEN in this stack |
| - | Triton attention FULL graphs (bench) | rounding | -12.6% per step | - | - | CLOSED (attention 32.5 vs 14.2 ms) |
| - | FA2 / PCIe IPC all-reduce / DP2xTP2 | - | won't start (FP8 KV) / not in FlashInfer 0.6.18 / flat, -36% KV | - | - | CLOSED |
| - | FP8 KV | - | already FP8 from the checkpoint | - | - | n/a |
Recommended 27B serving config: n32ret_kvmax = Jack's flags + --max-num-seqs 32 + retention 1600 + KV by
--gpu-memory-utilization 0.94 (drop --kv-cache-memory-bytes) + --enable-cumem-allocator + PYTORCH_CUDA_ALLOC_CONF=
expandable_segments:True, client concurrency 33. Lossless; no acc30 gate needed.
Not done: MTP tuning (3 draft tokens, INT8/hot-vocab draft head), embedding in host RAM (+0.64 GB/GPU), the top-K
logits + bigger-pool combination, INT4 at 48+ lanes over a full 90 min.
