# Flash-Next tok/s levers on 4x L4, from the ARC-3 kernel ledger (22-Oct-2026)

Goal (Son, 22-Oct ~7:40 PM ET): push FN stack48 tok/s as far as it goes on 4x L4, using what the ARC-3
"Backend kernel optimization" thread learned (`D:\codex-work\daniel-draft\kernels\KERNEL-LEDGER.md`).
Re-derive ideas only; never copy ARC-3 code. Keith's and dzjiann's ARC-3 work stays off-limits
(see `arc3-to-arc2-transfer.md`, section 0).

## Where a step goes today

From `out/lev-f-1022-final/serve_stack_fuse`: stack + fused skip-4, 34 lanes (17 per engine), 16k depth.
48.9 ms per step; the GPU is never idle (busy 1.02 because of side streams).

| Family | ms/step | Share | Largest kernel |
|---|---|---|---|
| MoE Marlin | 14.1 | 28% | 96 calls x 141.6 us |
| Comm | 11.5 | 23% | NCCL AllGather RING_LL 49 x 96.6 us; custom AR (TP pair) 97 x 39.3 us; NCCL ReduceScatter RING_LL 48 x 61.4 us |
| INT8 dense | 10.8 | 22% | Marlin 256-tile 49 x 111 us (5.4 ms); Triton 192 x 18.3 us (3.5 ms); Marlin 128-tile 48 x 38.8 us (1.9 ms) |
| BF16 small GEMMs | 3.8 | 8% | cutlass 169 x 13.2 us + cuBLAS splitKreduce 145 x 4.9 us |
| Attention | 3.0 | 6% | QSA int4 12 x 124 us; indexer MQA 12 x 106 us (grows with context) |
| GDN | 2.4 | 5% | 36 x 60.4 us |
| Glue (elementwise, norm, act, HC) | ~2.2 | 4% | |
| Routing | ~1.4 | 3% | moeTopK 0.56, refill 0.30, moe_sum 0.22, align 0.21, softmax 0.13 ms |
| Sampling | 1.0 | 2% | |

Memory per GPU (startup log):
- 13.24 GiB weights.
- About 1.0 GiB non-torch.
- 0.96 GiB activation peak at 4,096 batched tokens.
- 0.61 GiB of CUDA graphs.
- 5.93 GiB KV, which is 1,384,226 tokens per engine.

Async scheduling is already on. The TP pair uses vLLM's custom all-reduce (P2P works inside a pair). The ep and dp
groups use only PyNCCL.

## What carries over from ARC-3, and what doesn't

- **Lanes are the multiplier.** ARC-3 found experts at 92% of DRAM bandwidth, so no big exact gain was left in
  the experts. The same holds here: MoE and dense INT8 are weight-read bound at 17-24 rows per engine. Distinct experts
  per step saturate as lanes grow, so memory freed for KV buys tok/s almost linearly.
- **Communication has no ARC-3 equivalent.** They ran one GPU. Here it is 23% of the step, and it is
  latency-bound: 87 KB payloads take 61-97 us.
- **Never split rows into micro-batches** (DBO, pdmux). Every split re-reads all the weights. ARC-3 measured
  prefill/decode SM splitting as zero-sum. DBO failed here at startup ("Qwen4Exp PLE/QSA does not support
  dual-batch overlap"), and building it would cost more in weight re-reads than it hides. Dropped.
- **Measurement rules:**
  - Judge wall ms per step, not summed kernel time.
  - Changes under ~2% don't show in tok/s, so screen them with the lever runner's profile window.
  - Microbench with cold weights (more than 3x L2 in copies).
  - Prove anything that changes row counts or tie order against today's path.
  - Router top-k tie order must match exactly; ARC-3's Triton top-k flipped ties in 92% of rows.
- **SM120-only items don't apply:** PDL, FP4 KV, fa4, TMA tactics. ARC-3 tactic tables must be re-swept on sm89.

## Ranked levers

Tags:
- E = exact (bitwise, or rounding-level from a different reduction order).
- L = lossy, gated on eval120 solved/h plus a drift check.

### Phase A: free checks (one 4x L4 box, under an hour)

| # | Check | Why |
|---|---|---|
| A1 | `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH`: the transport for the dp/ep groups (P2P/IPC, SHM, or NET/Socket); `nvidia-smi topo -m`; `torch.cuda.can_device_access_peer(0,2)` and `(1,3)`; `/dev/shm` size | An 87 KB ring all-gather at 96.6 us is slow for SHM-LL. If it's Socket, or SHM capped by a small /dev/shm, fixing that is the cheapest win on this list. Cross-pair P2P decides C3. |
| A2 | Name the 49 x 111 us Marlin INT8 GEMM and the 169 cutlass bf16 GEMMs (shape, layer type) | Sets targets for K2/K3/L3 |
| A3 | KV bytes per token, split into INT4 attention, indexer keys and GDN-state share. Is the indexer cache bf16, and is it replicated on both TP ranks? | Sizes M5 |
| A4 | Does Qwen4Exp run its shared expert on vLLM's shared-experts side stream? | If not, C5 |

### Communication (11.5 ms per step)

| # | Lever | Tag | Expected |
|---|---|---|---|
| C1 | NCCL env sweep on a microbench at real payloads (AG/RS of 17-24 rows x 2560 bf16 plus topk ids/weights over the dp group): `NCCL_PROTO` LL / LL128 / Simple, `NCCL_ALGO` Ring / Tree, `NCCL_MIN_NCHANNELS`/`NCCL_MAX_NCHANNELS` 1-4, `NCCL_NTHREADS`, `NCCL_SHM_USE_CUDA_MEMCPY`, `NCCL_P2P_LEVEL=SYS` if A1 shows cross-pair P2P. Then a lever-runner window with the winner. | E | AG+RS 7.7 -> 4-5 ms (-5..7% step) |
| C2 | TP all-reduce backend: vLLM 0.30 lists `FLASHINFER_PCIE_IPC`. Time it against the 1-stage custom AR (39.3 us x 97 = 3.8 ms) at real sizes; also the 1-stage/2-stage threshold. | E | -1..2 ms |
| C3 | If P2P reaches all 4 GPUs: one-shot P2P dispatch and combine instead of NCCL ring. Gather = all-reduce of a zero-padded buffer (bitwise exact, since x + 0 = x); combine = one-shot reduce. Use vLLM's custom-AR IPC buffers or FlashInfer's PCIe IPC. | E (combine rounding-level) | AG 97 -> ~40 us, RS 61 -> ~40 us: ~-3.8 ms (~8%) |
| C4 | Fold the post-MoE TP all-reduce into the combine. Today each layer does AG(dp) -> experts -> RS(dp) -> AR(tp). A single 4-rank reduce to the owning engine replaces RS + AR. | E (rounding) | up to -1.9 ms |
| C5 | Shared expert and other MoE-independent work on a side stream across the AG/RS wait (only if A4 says it isn't already) | E | -0.5..1.5 ms |

### Memory for more lanes (the big multiplier)

| # | Lever | Tag | Expected |
|---|---|---|---|
| M1 | `--max-num-batched-tokens 2048` (activation peak 0.96 -> ~0.5 GiB) | E | ~+8% KV; prefill slightly slower |
| M2 | Capture only the decode sizes used at 24 per engine; FULL_DECODE_ONLY if prefill stays fast enough (graphs 0.61 GiB) | E | +0.2-0.4 GiB |
| M3 | NCCL buffers: smaller `NCCL_BUFFSIZE` and channel count (and fewer communicators if any are unused). Measure free memory before and after. | E | +0.1-0.5 GiB |
| M4 | `--gpu-memory-utilization 0.975` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | E | +0.3 GiB; prove with a full eval120 (no OOM) |
| M5 | FP8 indexer key cache, if A3 shows bf16. It also halves indexer reads, which grow with context (106 us/layer at 16k, roughly 4x at 65k). | L | Sized by A3; possibly +20-30% tokens |
| M6 | 8-bit GDN states (ARC-3 kss8 idea: int8 absmax per v row + fp32 scale) | L | Frees state memory; GDN 2.4 -> ~1.3 ms |
| M7 | KV-aware DP routing. The relaxed-pause run put all 51 pauses on one engine, so the engines fill unevenly. Send each new puzzle to the engine with lower KV use (patch the DP balancer or client-side pick). | E | Fewer preemptions at 56-64 lanes |
| M8 | Then a lane sweep with stock admission: 48 -> 56 -> 64 once M1-M4 (+M5/M6 if they pass) land | E | Where the tok/s jump is |
| M9 | Expert keep below 340 from the repair loop (fnx-topup owns it). Keep 256 frees ~2.5 GiB/GPU (~+40% KV) and cuts MoE reads. Wire it into M8 when round 2 lands. | L | Biggest single lever |

### Kernels (1-4% each; ARC-3 ideas re-derived for sm89)

| # | Lever (ARC-3 source) | Tag | Expected |
|---|---|---|---|
| K1 | Routing in one Triton kernel: softmax + top-k + skip refill (+ align) (kroute / kbafuse2). Ids must match today's exactly, ties included. | E | ~-0.8 ms |
| K2 | BF16 small GEMMs: skinny Triton kernel with in-kernel split-K (drops the 145 splitKreduce launches), or INT8 for the non-router ones (like hcd). The router stays bf16. | E / L | -1..1.5 ms |
| K3 | lm_head straight into fp32 logits, one launch over the head (klgf, klmh3/klmh4); FlashInfer sampler for top-k/top-p (sampling 1.0 ms) | E | ~-0.5 ms |
| K4 | HC glue fusion: combine + norm + gate mix + silu + adds in fewer kernels (kglue) | E | ~-0.8 ms |
| K5 | QSA int4 attention: loop-carried prefetch of the next block's positions/slots with 3 stages (kpf44: -4..6% on the kernel), ascending block order (kqsort) | E / rounding | Small now, grows with context |
| K6 | Marlin MoE / INT8 tactic sweep at 17-24 rows (kmoebm16). First check each call against the read floor (bytes / 300 GB/s); skip it if it's already there. | E | 0..-1.5 ms |

### Lossy model-level (Son's approval per gate)

| # | Lever | Expected |
|---|---|---|
| L1 | skip-3 (result pending) | |
| L2 | 3-bit experts (`jobs/fnx_int3`) | MoE bytes -25% plus memory; needs a real kernel |
| L3 | INT4 (W4A16 g128) for the largest dense matrices (the 111 us and 38.8 us Marlin INT8 calls); lm_head stays INT8, router bf16 | Bandwidth-bound: ~-3.5 ms (~7%) plus ~1 GiB/GPU |
| L4 | Prompt-lookup (n-gram) speculation: no extra memory, output distribution unchanged. First simulate the acceptance offline on saved FN eval120 transcripts (ARC-3's `ngram_sim.py` method). ARC-2 grids repeat rows, unlike ARC-3 games (which reached 1.34-1.41 tokens/step). Only test live if the sim shows >= ~1.8 tokens/step, because verify rows multiply dense and attention work. | |

## Order and protocol

1. **Phase A:** A1-A4, C1/C2 microbenches, and M1-M4 as startup KV-token readings. One box, ~$3.
2. **Lever-runner screens** (34 or 48 lanes, depth window + torch profile) for each exact winner, then a stacked screen.
3. **eval120** (90 min, lanes + 1 in flight, steady tok/s from minute 20, solved/h) on:
   - stack48 + the exact winners at 48 lanes, then at the lane count the freed memory allows;
   - a same-day stack48 control.
4. **Builds:** C3/C4, K1, K2, K4; then the lossy gates M5, M6, L3, L4.
5. **Winners go to the fnx-topup session** for the next Kaggle notebook version.
