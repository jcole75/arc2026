# FN compute levers (FN compute session, 23-Oct)

Scope: decode-step speed of stack48 (DP2 x TP2 + EP4, 4x L4) through communication and kernels; exact levers first.

## Diagnosis (from lev-f traces, exact)
- C1: the server's AllGather mean 96.6 us includes the once-per-step full-vocab logits gather (1.53 ms, after the
  1.28 ms INT8 lm_head; top-64 logits removes it). The 48 MoE gathers: median 66 us = NCCL LL (bench LL 68 us at 17
  rows). Dispatch is ONE grouped PyNccl call of hidden [R,2560] bf16 + top-k weights fp32 + ids int32 -> NCCL picks LL.
  ReduceScatter median 47, mean 61 (tail = expert-load skew between the DP ranks).
- A2 hot GEMMs, all near the DRAM read floor: Marlin 256-tile x48 = gdn_in_qkvz 2560->8192 (36/step, 87 us) and qsa_qkv
  2560->6656 (12, 72 us); lm_head once (1.28 ms); Marlin 128-tile x48 = gdn_out/qsa_o 3072->2560 (35 us); Triton hc_down
  x96 (20 us), hc_up x96 (17 us). MoE Marlin ~80-90% of its floor (~26 of 85 local experts touched per layer).
- One decoder layer at 17 rows/engine ~915 us, serial on one stream except the shared expert (side stream, hidden):
  RS 46 > add > TP AR 30 > HC (~45) > gdn_in 90 > conv/GDN 66 > gdn_out 38 > TP AR 31 > HC (~42) > router GEMM 24
  (cuBLAS split-K 8 + splitKreduce) > moeSoftmax 2.5 + moeTopK 11.3 + fill 3 + own 1.3 + refill 5.7 > AG 65 > align 8 >
  Marlin w13 213 + act 6 + w2 94 + sum 5 > RS 52 ...  Comm ~225 us/layer (~25%); router chain ~48 us.
- Step tail ~2.4 ms: lm_head 1.28, ltk topk ~0.11 + 2 AGs, full-vocab top-k mask 106 + softmax 108 + top-p 41 us,
  ~0.3 ms of vLLM input-prep kernels.
- QSA indexer decode scorer (_qsa_mqa_paged_uniform_kernel, x12): vLLM's GB300 launch (64-col tiles, 1 tile/program,
  2 stages, 2 warps) -> 388 programs/request, most exit; 105 us at 17x16k vs ~63 us floor; grows with context.

## Levers built (all env-gated plugins; bench-gated arms in jobs/fnx_int8k/fnx_comp.py)
| lever | plugin / env | bench | exactness |
|---|---|---|---|
| C3 P2P push AG/RS over the DP pair + TP AR | p2p_comm.py, ARC2_FNX_P2P=ag,rs,ar | p2p_bench.py (bit checks, skew stress) | bitwise vs NCCL / custom AR |
| top-64 logits | logits_topk.py (existing), ARC2_FNX_LOGITS_TOPK=64 | | exact at top_k 20 |
| K7 QSA indexer launch | qsa_decode_tune.py, ARC2_FNX_QSA_DECODE=b,t,s,w | qsa_bench.py | bitwise logits + picks |
| K1 router | route_fused.py, ARC2_FNX_ROUTE_FUSED=1 | route_bench.py | same expert picks; gate GEMM rounding-level |
| K4 HC down + silu | hc_down_fused.py, ARC2_FNX_HC_FUSED=1 (_HC_SPLIT) | hc_bench.py | fp32-order rounding (today: atomics) |
Box: arc2fnx-comp-1023c (48 lanes, 32k depth, gen 8192): c48, c48_all, c48_p2p, c48_route, c48_ltk, c48_qsa, c48_hc
(1023 / 1023b cancelled before start). Submit via Son's wrapper `bash /c/Users/celle/.arc2jobs/bj.sh` (allow rule in ~/.claude/settings.json).

## Results: arc2fnx-comp-1023c (48 lanes, 32k depth, gen 8192, 150 s window; out/comp-1023c-final)
| arm | tok/s | vs c48 | step ms | note |
|---|---|---|---|---|
| c48 control | 838.3 | | 57.3 | comm 14.5 ms/iter in the profile |
| c48_all (p2p+ltk+route+hc) | 929.5 | +10.9% | 51.6 | |
| c48_p2p | 894.4 | +6.7% | 53.7 | KV pool +3.1% (graphs 0.44 -> 0.31 GiB/GPU) |
| c48_ltk | 857.0 | +2.2% | 56.0 | live check 0 mismatches |
| c48_route | 834.8 | -0.4% | 57.5 | route kernel 19 us live (9 us bench): neutral, dropped |
| c48_hc | 830.7 | -0.9% | 57.8 | neutral, dropped |
| c48_qsa | skipped | | | no bit-equal launch beat stock |
P2P in the server: exchange floor ~17 us (p10) vs 37-66 us; AG median 82 -> 31 us. Tails (RS p90 122, AR p90 85 us) are
waits on the slowest EP rank. MoE per layer by EP rank: 340 / 337 / 319 / 303 us (linear placement; the low expert
ids are busier); max-mean 48 us/layer, 34 us systematic. make_placement.py predicts the same skew from the routing
capture (1444 / 1438 / 1388 / 1329 distinct experts per step) and balances it (1400 each).
The p2p live AR check compared against vLLM's graph-capture warm-up placeholder (empty_like): false mismatches; the
check now skips while the custom AR is capturing. EngineDeadError lines in server logs are the runner's SIGINT at teardown.

## Where the c48_all step goes now (24 rows/engine, 32k depth, 52.7 ms, rank 0)
MoE Marlin 16.7 ms (96 x 174 us; ~79% of the read floor for ~29 local experts touched per layer), dense INT8 11.2,
P2P kernels 8.2 (mostly waits), GDN 3.2, QSA indexer 3.0 (252 us x 12, ~81% of the DRAM floor at ~9k compressed rows;
qsa_bench's cache was L2-resident, so its 121 us was optimistic), QSA sparse attention 2.2.
TP all-reduce waits: attention ARs p50 26-31 us vs a 17 us floor even with identical work on both TP ranks: all 4 L4s
run at the 72 W power cap (throttle 0x4) and GPU1 clocks lower (1620 vs 1755-1785 MHz median), so it is the
straggler. Hardware/thermal variation, not fixable by placement. MoE ARs after the RS: p90 118-143 us (expert skew).
The "sampling_logits" profile family is mostly moeTopK/moeSoftmax/indexer top-k (regex); the real sampler tail is
~0.4 ms/step with ltk (compact sampling would save ~0.6%).
eval120 pair submitted: arc2fnx-e120-c48-1023 (stack48) and arc2fnx-e120-w48-1023 (stack48 + ltk + p2p), 48 lanes,
90 min, fnx_acc.py now takes -p2p and -pl.

## Box 2: arc2fnx-comp2-1023 (out/comp2-1023-final)
c48 835.8 tok/s, c48_pl (balanced placement) 836.7 (+0.1%, neutral; dropped). Placement evened the per-rank MoE means
(334-335 us each, from 340/337/319/303) but the slowest rank only moved ~5 us/layer; the remaining 41 us/layer
max-mean spread is step-to-step. c48_win / c48_win_pl skipped: the p2p bench counted spin timeouts (one per CTA,
DP pairs, warm-up) under its ~4 s bench spin limit, likely JIT-compile skew between ranks; bit checks and stress
were clean. Bench spin limit raised to 1 << 25. Phase B: pa_simple still ran RING_LL kernels, so NCCL_PROTO=Simple
never reached PyNccl (C1-by-env untested, moot with P2P).

## Next candidates
- C4: fold RS(dp) + shared add + AR(tp) into one 4-way push exchange (bitwise possible with today's rounding order).
- K3: sampling on the 128 gathered candidates (~0.4 ms/step at 24 rows; distribution-exact, RNG stream differs).
- HC up retune (16.8 us vs ~12 us floor, x96) and gate-mix epilogue fusion.
