# FN (Qwen3.8 Flash-Next) lever table, 22-Oct (FN lever session)

Base: keep-340 tau, INT8 dense (gdn,qsa,hc_up), INT4 KV + BF16 indexer, DP2xTP2+EP4 (dp), util 0.96, 34 lanes,
graphs 1..17/engine. Speed = fnx_int8k synthetic decode, 34 lanes at 16k depth, 150 s window (lev-a marlin control).

## Protocol change (Son, 22-Oct ~06:40Z)
Gains count only from eval120 timed runs with full lanes: all 172 outputs, 90-min window, client concurrency =
lanes + 1, steady tok/s from minute 20, solved per hour from outputs completed in the window, same-day base control.
The fixed-lane table below is kernel diagnostics only, never the gain. targets30 stack/stackfp8 boxes cancelled.
Queued: arc2fnx-e120-{base, tb60k}-1022 and, with the fused refill, arc2fnx-e120-{stackf, stack48f (48 lanes), stackfp8f (30 lanes)}-1022.

## eval120 timed runs (the protocol's numbers)
Spot preemptions cut several windows; a cut window is scored from the attempt's synced files (e120partial.py:
steady state from metrics.jsonl, completions placed in time by vLLM's request_success_total).
| arm | window | steady tok/s (min 20 on) | lanes run/wait | KV mean/max (sum of 2 engines) | completed | solved | solved/h |
|---|---|---|---|---|---|---|---|
| stackf (skip4+fuse+lmh8+hcd+embed+mix, 34 lanes), attempt 1 cut | 51 min | 662.7 | 34.0 / 1.0 | 1.19 / 1.41 | 18 | 12 | 14.0 (front-loaded: smallest tasks first) |
| base int8 34 lanes, attempt 1 cut | 9 min | — (whole 579.1) | 34.0 / 1.0 | | 0 | | |
| base int8 34 lanes, full (attempt 2) | 90 min | 533.8 (whole 541.0) | 34.0 / 1.0 | 1.32 / 1.61, 0 preemptions | 42 (15 capped) | 17 | 11.3 (by min 50: 10 of 15) |
| stack48f (stack + fused refill, 48 lanes), full | 90 min | 774.2 (whole 789.3) | 47.9 / 1.0 | 1.58 / 1.99, 4 preemptions (min 56-68) | 59 (24 capped) | 25 | 16.7 (by min 50: 17 of 20) |

| base + thinking budget 61,440, 34 lanes, full | 90 min | 520.7 (whole 530.7) | 34.0 / 1.0 | 1.32 / 1.62, 0 preemptions | 47 (8 capped) | 24 | 16.0 (by min 50: 13 of 19) |

| stackfp8f (stack + FP8 KV + fp32 SSM, 30 lanes), full | 90 min | 586.6 (whole 595.9) | 29.9 / 1.1 | 1.70 / 1.93, 6 preemptions | 48 (17 capped) | 21 | 14.0 (by min 50: 17 of 23) |

| skip2 (stack48 with own top-2), full | 90 min | 832.3 (whole 850.4) | 47.2 / 1.8 | 1.58 / 1.99, 6 preemptions | 61 (30 capped, 30 parsed) | 20 | 13.3 (by min 50: 16 of 23) |

| skip4k8 (skip-4, refill capped at 8 slots), full | 90 min | 769.5 (whole 785.2) | 47.4 / 1.5 | 1.57 / 2.00, 10 preemptions | 58 (28 capped) | 22 | 14.7 (by min 50: 17 of 21) |
| skip1 (own top-1 only), full | 90 min | 906.4 (whole 923.8) | 47.4 / 1.6 | 1.58 / 2.00, 20 preemptions | 62 (29 capped, 5 parsed) | 2 | 1.3 |
| stack48p (strict pause-in-place, 48 lanes), full | 90 min | 752.3 (whole 772.3) | 47.6 / 1.4 | 1.57 / 2.00, 2 fallbacks; 76 pauses, 135.8 paused lane-min, 12,172 held steps | 58 (27 capped) | 21 | 14.0 |
| stack64p (strict pause-in-place, 64 lanes), full | 90 min | 653.6 (whole 724.1) | 55.0 / 9.9 | 1.95 / 2.00, 17 fallbacks; 441 pauses, 791.8 paused lane-min, 69,398 held steps | 55 (22 capped) | 20 | 13.3 |
Strict pause loses on FN: stock stack48 had only 4 preemptions to save; pausing idles ~1.5 lanes at 48, ~9 at 64.
| skip3 (own top-3), full | 90 min | 796.2 (whole 813.5) | 47.2 / 1.8 | 1.56 / 1.99, 11 preemptions | 58 (29 capped, 27 parsed) | 21 | 14.0 (by min 50: 13 of 18) |
Skip sweep at 48 lanes (solved/h): skip-4 16.7 > skip4k8 14.7 > skip-3 14.0 > skip-2 13.3 > skip-1 1.3. Keep skip-4.
skip-1: +17% tok/s but the model breaks (2 solved, 5 of 62 parsed): drop.
skip4k8: no speed gain (the loaded set is still the union of own top-4; the cap only drops refill slots), more cap-outs: drop.
skip-2 vs skip-4 at 48 lanes: +7.5% steady tok/s but 13.3 vs 16.7 solved/h, 6.9 vs 9.0 solved/M, cap-outs 49% vs 41%.
FP8 KV verdict: 14.0 solved/h at 30 lanes vs 16.7 for INT4 KV at 48 lanes; solved/M 9.6 vs 9.0 is within noise. Drop FP8 KV.
tb60k vs base: 16.0 vs 11.3 solved/h, mean 40.1k vs 46.4k tokens per completed output; only 2 forced answers solved in
each run, so most of the +7 is sampling noise on outputs that never reach the budget. One run each.
stack48f vs base (same day, one run each): +45% steady tok/s, +48% solved per hour (25 vs 17 in 90 min).
MTP-1 diag (lev-g, chat workload, 32 lanes): +27% per lane at 0.705 acceptance, but KV pool 2.05M -> 1.30M (-36%):
at full lanes the lost lanes outweigh it. Pause-in-place (Son, 22-Oct): arc2fnx-e120-stack64p-1022 queued (64 lanes).

## Kernel diagnostics: synthetic decode at fixed lanes (34 lanes, 16k depth)
| lever | tok/s | vs 566.4 | KV pool (tokens, both engines) | lossy | verdict |
|---|---|---|---|---|---|
| skip4 (own top-4, refill from loaded experts) | 637.3 | +12.5% | 2.19M | yes | PASSES: 13/30 vs 12/30 base, 506 vs 448 whole-run |
| skip6 | 594.8 | +5.0% | 2.19M | yes | fallback if skip4 fails |
| lmh8 (INT8 lm_head) | 579.4 | +2.3% | 2.37M (+5.4%) | yes | in stack gate |
| humming dense (k8bench "best") | 567.1 | +0.1% | 2.14M (-4.7%) | no | drop |
| marlin (control) | 566.4 | — | 2.25M | — | |
| embed on host (UVA) | 565.7 | -0.1% | 2.53M (+12.5%) | no | keep: lanes for FP8 KV |
| MoE 16-row blocks | 557.6 | -1.6% | | no | drop |
| sequence-parallel MoE (moesp) | 530.4 | -6.4% | 2.10M | no | drop (comm 13.3, MoE 26.4 ms) |
| expandable_segments | boot fail | | | | drop: breaks custom all-reduce (custom_all_reduce.cuh:164) |
| humming MoE @ util 0.90 | OOM at load | | | | drop on L4 (20.9 of 22 GiB allocated) |
| mix (Triton for HC up/down shapes) | 567.5 | +0.2% | 2.24M | no | keep in stack (HC down speed lands in lev-e) |
| hcd (INT8 HC down) | lev-d arm hit the old loader bug | | | yes | PASSES: 12/30 vs 12/30 base, 465 vs 448 whole-run | k8bench: Triton HC down 19.8 us vs Marlin 28.3 vs BF16 32.5 (x96/step) |
| stack (embed+lmh8+hcd+skip4, Triton small layers) | 675.9 | +19.3% | 2.71M (+20.6%, 41 fit at 66k) | yes | eval120 arms queued |
| stack + FP8 KV + fp32 SSM | 634.7 | +12.1% | 1.53M (23 fit at 66k) | yes | KV 74%/engine at 34x20k: fp32 Mamba state ~1.8% of the pool per lane |
| MTP-1/-2 on chat | lev-e chat arm measured nothing (5 of 34 chat lanes ended early, so the all-34-resident wait timed out); MTP-1 booted (Qwen4ExpMTP, pool 1.30M). Rerun as lev-g with a 30-lane wait and 8k gen | | | no | |
| stack + fused refill (lev-f; same-box stack 674.1) | 714.2 | +26.1% (+5.9% on the stack) | 2.77M | no (vs skip4) | skipfuse_check: 0 bad cases; 7.1 us/layer vs 57 |
| stack + top-64 logits gather (lev-f) | 690.0 | +21.8% (+2.4% on the stack) | 2.71M | no (exact at top_k 20) | |
| stack + fused refill + top-64 logits (lev-f) | 727.1 | +28.4% (+7.9% on the stack) | | no | candidate for the next eval120 stack |

lev-f profiles (rank 0 ms/iter): stack 53.3 = MoE 13.7, comm 13.2, INT8 dense 10.8 (lm_head + HC down now INT8),
elementwise 3.6, BF16 GEMMs 3.8; fused refill -> elementwise 1.65; top-64 logits -> comm 10.2 (stack_ft span 47.4).
Generation config: temperature 1.0, top_k 20, top_p 0.95, so the top-64 gather is exact. The plugins' live checks
logged nowhere (no handler on the "arc2_fnx_plugins" logger in vLLM processes); fixed to "vllm.arc2_fnx_plugins".
skip4 profile (rank 0, 55.6 ms/iter): MoE 13.3 (was 23.3), comm 12.9, BF16 GEMMs 9.9, INT8 dense 7.9,
elementwise_copy 3.4 (was 1.0: the refill's small ops), attention 3.0, GDN 2.5, sampling 1.6.

## targets30 (Jack's panel, client unchanged; +/-4-5 solves run to run)
| arm | solved | tokens | solved/M | whole-run tok/s | cap-outs |
|---|---|---|---|---|---|
| int8 (21-Oct) | 12/30 | 1.516M | 7.9 | 448 | 12 |
| int8 + thinking budget 61,440 (tb60k) | 15/30 | 1.467M | 10.2 | 441 | 4 |
| tb60k replicate r2 (same config) | 10/30 | 1.530M | 6.5 | 450 | 2 |
| int8-fp8kv-ssm32, 16 lanes | 14/30 | 1.428M | 9.8 | 306 | 9 |
| int8-skip4 (no budget) | 13/30 | 1.551M | 8.4 | 506 | 12 |
| int8-hcd (no budget) | 12/30 | 1.568M | 7.7 | 465 | 13 |
| int8 continue-then-force (cc) | 15/30 | 1.766M | 8.5 | (+re-read of 12 traces) | |
| 27B reference | 15/30 | ~1.23M | 12.2 | 442 | |
Replicates disagree by 5 (r1 15, r2 10; 9 solved in both, union 16): budget forcing is neutral on solves (mean 12.5).
Running: tb60kph (phrase before </think>).

Notes: an earlier think budget does not raise solves/M (5 of the 15 tb60k solves end after 50k tokens).
INT4 targets30 run peaked at 53% of its KV pool at 30 lanes (~48k tokens per lane), so FP8 KV with the reclaimed
pool (~1.5M) should hold ~30 lanes on targets30 instead of 16.

## Phase A and the tok/s push (Son, 22-Oct ~7:40 PM ET; levers in D:\codex-work\arc2-vllm-fnx\fn-tps-levers-2026-10-22.md)
- L4 n-gram (prompt-lookup) speculation, offline sim on 101 FN eval120 traces (4.71M generated tokens), n-gram 4/3/2:
  1.309 / 1.355 / 1.380 tokens per verify step at K = 2 / 4 / 8 (per-trace medians 1.30 / 1.33 / 1.35). Gate was ~1.8.
  Dropped without a live test. Tool: jobs\fnx_speed\ngram_accept_sim.py.
- A4 from vLLM 0.30 source: Qwen4Exp's MoE block is Qwen3Next's (SharedFusedMoE); the shared expert runs on vLLM's
  side stream for batches up to VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256 unless VLLM_DISABLE_SHARED_EXPERTS_STREAM
  is set. pa_base's profile streams confirm it.
- C2 switch: VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 (TP group only; opt-in, no fixed reduction order -> rounding-level).
- Phase A box: arc2fnx-phasea-1022 (48 lanes): phasea_static (topo, peer access, /dev/shm), ncclbench (11 NCCL envs),
  pa_base (NCCL INFO, record_shapes profile, KV census), pa_m1..m4 (startup KV pool), pa_fiar (C2), pa_nccl (C1 winner).
- A1 (exact): topo all PHB, one NUMA node; can_device_access_peer True for all 12 pairs; /dev/shm 64 GB; NCCL 2.29.7.
  NCCL default transport SHM/direct between every pair (P2P/CUMEM only with NCCL_P2P_LEVEL=SYS); NET Socket, no IB.
- C1 microbench (us/call, graph-timed, 17/24 rows x 2560 bf16): default=Simple ag2 43.7/53.5, rs2 43.2/47.8, ag4
  95.6/116.6, rs4 92.6/108.2, NCCL ar2 55.5/65.8; LL/LL128 worse (ag2 63-71/83-94); P2P_LEVEL=SYS ag2 48.5/56.5 but ag4
  365/481. Winner NCCL_PROTO=Simple. Gap: the server's DP-pair AG/RS run RING_LL at 96.6/61.4 us (34 lanes) vs 43.7/43.2.
- Phase A result (arc2fnx-phasea-1022): ncclbench's NCCL_SHM_USE_CUDA_MEMCPY=1 run hung, its workers kept ~362 MB/GPU,
  so pa_base / pa_fiar OOMed and pa_m4 did not start (fixed: config dropped, leftovers killed).
  A3 census per engine/GPU: GDN state 36 layers bf16 ~0.82 MB/layer/lane (~29 MB per lane), PLE 184 KB/lane, indexer bf16
  1 KV head (whole on both TP ranks): raw-key ring (12 layers) + compressed keys 64 B/token/layer (12) beside INT4 QSA KV
  64 B/token/layer (12); 516 blocks/engine, 3,104-token attention blocks.
  C2: this FlashInfer build lacks PcieIpcAllReduceWorkspace -> falls back; dropped. M1 +14.4% pool, M2 +5.8%, M3 +0.1%.
  Phase B: arc2fnx-phaseb-1023 (pa_base, pa_simple, pa_m1t, pa_m2t, pb_stack, pa_m4).

## KV capacity (this session, from 23-Oct; compute speed moved to the "ARC-2 kernel optimization" session)
- M7 (KV-aware DP routing): vLLM 0.30's DPLBAsyncMPClient scores engines by max(inflight, waiting + running) and adds
  KV pressure only when an engine has waiting requests (+waiting * 6 * max(0, kv - 0.5)). With lanes + 1 in flight a
  new puzzle goes to the engine that just freed a lane, so KV-aware routing only matters once KV binds before lanes
  (the 56-64 lane sweep). Build it if the sweep shows per-engine imbalance.
- Census: both attention caches have 1 KV head (INT4 QSA main KV and bf16 indexer), so every TP pair stores each token's
  KV twice. DP4 x TP1 would hold each lane's tokens once (~+25% context per lane at 48 lanes by estimate) but replicate
  ~1.9 GB/GPU of dense weights and slow the step ~20% (dense reads x2, 4-rank MoE gathers): a wash by estimate.
- Phase B (arc2fnx-phaseb-1023, 48 lanes, 16k, synthetic, exact): pa_base 847.3 tok/s (pool 2.734M); pa_simple (NCCL_PROTO=Simple)
  838.0 (-1.1%, noise: comm time in the server is partly peer wait); pa_m1t (2,048 batched tokens) 843.8 (-0.4%) with pool
  3.132M (+14.6%, 47 lanes fit at 66k). pa_m2t / pb_stack / pa_m4 pending.
- Kernel session (arc2fnx-comp-1023c, 48 lanes, 32k): control 838.3; p2p 894.4 (+6.7%, pool +3.1%); ltk 857.0 (+2.2%);
  all 929.5 (+10.9%); fused router and fused HC down neutral (dropped). Its notes: fn-compute-levers-1023.md.
  Plan: it runs eval120 stack48 control + stack48-ltk-p2p; I then run the lane sweep (56/64) on ltk-p2p + M1.
- Phase B: pa_m2t (FULL_DECODE_ONLY graphs 4/8/16/24) 845.1 tok/s (-0.3%) with pool 2.901M (+6.1%). pb_stack, pa_m4 pending.
- Lane sweep queued (eval120, 90 min, lanes+1): ltk + p2p + M1 (FNX_ACC_BATCHED=2048) + M2 (FNX_ACC_DECODE_GRAPHS=1) at
  48 / 56 / 64 lanes: arc2fnx-e120-w48m-1023, -w56m-1023, -w64m-1023. Kernel session's same-day pair: arc2fnx-e120-c48-1023
  (stack48 control) and arc2fnx-e120-w48-1023 (ltk + p2p at 48).
- Phase B final (download D:\codex-work\arc2-vllm-fnx\out\phaseb-final): pb_stack (NCCL Simple + M1 + M2) 836.7 tok/s (-1.3%,
  Simple's -1.1% plus noise) with pool 3.292M (+20.4%, 49 lanes fit at 66k); M1 + M2 without Simple is what the lane sweep
  uses. pa_m4 (util 0.975, startup only) booted clean, pool 2.891M (+5.7%); not yet tested under load (needs a full eval120
  without OOM). pa_base shape-recorded profile (DP1 ranks parse; DP0 traces show 0 kernels): 57.5 ms/iter = MoE Marlin 15.9,
  comm 15.4, dense INT8 11.1, attention 4.1, other GEMM 3.8, GDN 3.6 ms. Sent to the kernel session.
- Correction to the census line above: FN has num_key_value_heads 2, so under TP2 each rank holds its own QSA head
  (main KV not duplicated). Only the indexer's compressed keys (1 MQA key head, 64 B/token/layer bf16) are held on both
  ranks. Per GPU per token: 12 x (264 B INT4 main KV, head 256 + 64 B indexer) = 3,936 B. DCP is not the 2x lever I
  assumed; DP4 x TP1 would also un-shard the GDN state (59 MB/lane). Both dropped.
- Where KV binds (eval120 metrics, kv% summed over 2 engines): stack48f reaches 195-199% by minute 50-60 (4 preemptions);
  stack64p saturates at minute 30 and gen tok/s falls 1,021 -> 486-640. Solved outputs' completion tokens over all e120 runs
  + h2h (n=223): p10 6.6k, p25 17k, median 33k, p75 44k, p90 56k; 65% of solves under 40k. Unsolved run to the 65,536 cap.
  So lanes are worth a lot while per-lane speed stays >= ~12 tok/s; KV is the binding constraint past 48 lanes.
- KV waste found (vLLM 0.30 packed hybrid pool, kv_cache_utils._get_packed_kv_cache_groups): a block is the widest group's
  pages side by side = 12 indexer + 12 QSA layers at 3,104 tokens = 12.2 MB. Each lane also takes one block per state group:
  3 GDN groups (12 x 817 KB = 9.8 MB used), PLE (184 KB used), indexer raw-key ring (12 KB used): 61 MB of blocks for 30 MB
  of state, plus ~6 MB of tail. vLLM picks 3,104 so one attention page covers a GDN state and pads state pages to it, which
  the block-outermost packing does not need. Plugin ARC2_FNX_KV_BLOCK=<tokens> (kv_block.py, stub test
  tests/test_stub_kv_block.py) sets the block and leaves state pages unpadded; the packing then splits GDN into more groups.
  Model (scratch kvpack_model.py, 7.05 GiB/GPU): lanes per engine at 55k context 26.9 (3,104) -> 27.5 (2,496) -> 29.1
  (1,248, 9 groups) -> 29.6 (832, 12 groups): +8% at 1,248, +10% at 832. Box arc2fnx-kvpack-1023 (48 lanes, 16k synthetic):
  pk_base (M1 + M2), pk_b1248, pk_b832 (decode tok/s for the extra groups), pk_b2496 (startup), pk_b1248u (+ util 0.975),
  pk_bt1024 (1,024 batched tokens, startup); greedy.json (4k/8k/16k context, batch 1) must match pk_base's text.
  eval120 knobs: FNX_ACC_KV_BLOCK, FNX_ACC_UTIL (fnx_acc.py).
- Next KV levers: indexer-key token sharding across the TP pair (each rank stores half the compressed keys, local top-k,
  all-gather candidates, exact merge): indexer bytes 768 -> 384 per token per GPU (~+10% lanes) and halves indexer scoring per rank. Lossy
  (Son's approval): M5 FP8 indexer keys (~+10%), M6 8-bit GDN state (~+5% at 55k).
- Correction (kernel session's Phase B trace diff): pa_simple's traces still show NCCL RING_LL all-gather / reduce-scatter /
  all-reduce, the same kernels as pa_base, so NCCL_PROTO=Simple never reached vLLM's PyNccl communicators. The -1.1% compared
  two identical protocol setups; Simple was never tested in the server. Moot with -p2p (P2P replaces the DP/TP collectives;
  only the logits gather, which -ltk removes, and one u8 all-reduce stay on NCCL). p2p's +3.1% pool comes from smaller
  CUDA-graph memory, which M2 also shrinks, so p2p + M1 + M2 may overlap partly; the lane sweep (w48m/w56m/w64m) shows it.
- Kernel session, arc2fnx-comp2-1023: balanced expert placement (-pl) neutral, c48_pl 836.7 vs c48 835.8 tok/s (+0.1%).
  It evens the per-EP-rank MoE means (340/337/319/303 -> 334-335 us) but the slowest rank drops only ~5 us/layer; most of
  the spread (41 us/layer max - mean) is step to step. Not folded into the KV sweep. The p2p bench's warm-up spin limit
  tripped (JIT on one rank); fnx_acc's -p2p does not gate on the bench, so the sweep is unaffected.
- Lane sweep in flight, w48m partial (46 min): pool 3.318M (+21% vs stack48f's 2.734M), steady 874 tok/s from minute 20,
  kv 160% at minute 40 (stack48f 182%), 0 preemptions; 12 of 15 completed solved. Control c48 now running.
- w64m cut by a preemption at 53 min (download out\e120-w64m-cut1; the box restarted its window): pool 3.32M, gen tok/s
  1,105 (min 10) / 1,021 / 1,020 / 944 / 775 (min 50); KV hits 200% at minute 40 (stack64p: minute 30) with 11
  preemptions by min 53. Steady min 20-53: 974 tok/s (w48m 874 at 20-46, +11%). 14 of 18 completed solved. At 64 lanes the
  pool still binds ~10 min before the first wave ends: kvpack + util 0.975 (~+14%) should move it to ~min 45-50.
- w48m final (arc2fnx-e120-w48m-1023, ltk + p2p + M1 + M2, 48 lanes, eval120 90 min, lanes + 1): 28 solved of 64 completed
  -> 18.7/h; steady 864.3 tok/s (whole 875.5), 0 preemptions, KV max 167% (of 200). Against stack48f (22-Oct, same arm
  without ltk/p2p/M1/M2): 25 of 59 -> 16.7/h, steady 774.2, 4 preemptions, KV max 199%. +11.6% steady tok/s; the same-day
  control (c48) is still running, so the solved/h gap is not yet a same-day comparison. CSV fn-perout-e120-w48m-*.csv.
- w56m final (arc2fnx-e120-w56m-1023, same arm as w48m at 56 lanes, lanes + 1): 28 solved of 69 completed -> 18.7/h (w48m
  18.7/h, 28 of 64); steady 920.2 tok/s (+6.5% vs w48m's 864.3), 4 preemptions at ~minute 60, KV 199.5% at minute 60 (the
  first wave's long traces). Both runs finish most of their first wave at minutes 50-60 (lanes at the 65,536 cap), so the
  second wave gets ~25-30 min and only short solves land. More tok/s did not turn into more solves at 56 (solve counts are
  +/-4-5 run to run). CSV fn-perout-e120-w56m-*.csv.
- Same-day control c48 (arc2fnx-e120-c48-1023, stack48 without ltk/p2p/M1/M2, 48 lanes): 24 solved of 59 -> 16.0/h, steady
  776.3 tok/s, 6 preemptions, KV max 190.7% (download out\e120-c48-final). w48m vs c48 (same day): 18.7 vs 16.0 solved/h,
  864.3 vs 776.3 steady tok/s (+11.3%), 0 vs 6 preemptions, 64 vs 59 completed. Solve sets: 17 shared, 7 only c48, 11 only
  w48m; on the 56 both completed 22 vs 24. The tok/s gain is clean; the solves gap is within noise. kvpack pk_base (same
  box, synthetic 48 lanes 16k): pool 3,291,855, 855.0 tok/s, greedy 9/9 recorded. CSV fn-perout-e120-c48-*.csv.
