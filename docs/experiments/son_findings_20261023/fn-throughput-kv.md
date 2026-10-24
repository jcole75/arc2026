# Flash-Next on 4x L4: throughput and KV capacity, 23-24 Oct, from the FN lever session

Code: Son's D:\codex-work\arc2-vllm-fnx (uncommitted). Eval runner jobs/fnx_acc_k340/fnx_acc.py, lever runner
jobs/fnx_int8k/fnx_int8k.py, plugins fnx/plugins/arc2_fnx_plugins/. Compute kernels (top-64 logits, P2P collectives)
come from the "ARC-2 kernel optimization" session; this note covers its numbers only where they feed the KV runs.

Stack (stack48): keep340_tau experts, INT8 dense + INT8 lm_head + INT8 HC down on our Triton W8A16 (`mix`), host
embedding, skip-4 expert refill (fused Triton), INT4 per-token-head KV with a bf16 indexer, DP2 x TP2 + EP4, vLLM 0.30,
util 0.96. eval120 arm string: `int8-skip4-fuse-lmh8-hcd-embed-mix`, plus `-ltk` (top-64 logits) and `-p2p` today.

Protocol (Son, 22-Oct): eval120 (all 172 outputs), 90-minute window, client concurrency = lanes + 1, steady tok/s from
minute 20, solved/h from outputs completed inside the window, against a same-day control. Synthetic lever-runner runs
(fixed lanes, fixed depth) are diagnostics only.

## eval120 results
| run | lanes | levers | solved / completed | solved/h | steady tok/s | preempt | KV peak (of 200%) |
|---|---|---|---|---|---|---|---|
| stack48f (22-Oct) | 48 | - | 25 / 59 | 16.7 | 774.2 | 4 | 199% |
| c48 (23-Oct, same-day control) | 48 | - | 24 / 59 | 16.0 | 776.3 | 6 | 191% |
| w48m (23-Oct) | 48 | ltk + p2p + M1 + M2 | 28 / 64 | 18.7 | 864.3 | 0 | 167% |
| w56m (23-Oct) | 56 | ltk + p2p + M1 + M2 | 28 / 69 | 18.7 | 920.2 | 4 | 199.5% |
| w64m (23-Oct, rerun) | 64 | ltk + p2p + M1 + M2 | 20 / 72 | 13.3 | 908.5 | 23 | 200% from min 40 to 60 |

- Same day at 48 lanes, w48m vs the c48 control: steady tok/s 864.3 vs 776.3 (+11.3%), 0 vs 6 preemptions, 64 vs 59
  outputs completed, 18.7 vs 16.0 solved/h. The control matches 22-Oct's stack48f (774.2), so the baseline is stable.
  The speed gain is clean; the solve gain is within noise: 17 solves shared, 7 only in c48, 11 only in w48m, and on
  the 56 outputs both completed 22 vs 24.
- 64 lanes is worse at today's pool. KV is full from minute 40 to 60; at minute 60 50 lanes run and 52 requests wait
  (preempted ones queued for recompute); gen tok/s falls 1,104 (min 10) -> 732 (min 60), so steady tok/s ends below
  56 lanes. The first try (cut by a Spot preemption at 53 min) showed the same: full from minute 40.
- Same outputs, four runs: on the 52 outputs that c48, w48m, w56m and w64m all completed, solved 20 / 22 / 21 / 16 and
  ran to the 65,536 cap 22 / 23 / 24 / 30. Fewer solves and more cap-outs on the same puzzles coincide with w64m's 23
  preemptions. vLLM 0.30 keeps a resumed request's seeded generator, so it is not a seed reset; it may be noise or a
  recompute effect, unproven. The next KV runs log preemptions per request (ARC2_FNX_PREEMPT_LOG) to settle it.
- Verdict: 48-56 lanes at today's pool; 64 lanes needs the KV levers below first.
- Solve counts are noisy. w48m and w56m solved 21 of the same outputs and 7 different ones each way; on the 62
  outputs both completed, 27 vs 25. Steady tok/s is the clean signal: 864 -> 920 (+6.5%) from 48 to 56 lanes.
- Why more tok/s has not yet meant more solves: in both runs most of the first wave ends at minutes 50-60 (unsolved
  outputs run to the 65,536-token cap), so the second wave gets 25-30 minutes and only short solves land.
- Where KV binds: 48 lanes peaks at 167% (no preemption); 56 lanes touches 199.5% at minute 60; 64 lanes is full from
  minute 40 (stack64 without M1/M2 was full at minute 30).
- Solved outputs' completion tokens over all FN eval120 runs (n=223): p25 17k, median 33k, p75 44k, p90 56k.

Per-output CSVs: [fn-perout-e120-c48.csv](fn-perout-e120-c48.csv), [fn-perout-e120-w48m.csv](fn-perout-e120-w48m.csv),
[fn-perout-e120-w56m.csv](fn-perout-e120-w56m.csv), [fn-perout-e120-w64m.csv](fn-perout-e120-w64m.csv) (task,
test_index, finish, completion_tokens, parsed, correct, cells_wrong).

## Levers in these runs
| lever | what | exact? | measured |
|---|---|---|---|
| ltk | each TP rank gathers its top-64 logits, not the full vocab | yes at top_k 20 (generation_config) | +2.2% synthetic |
| p2p | push-based P2P all-gather / reduce-scatter / all-reduce over PCIe (Triton) | bit-identical to NCCL in live checks on w48m traffic | +6.7% synthetic, +3.1% KV pool |
| M1 | `--max-num-batched-tokens 2048` (smaller activation peak) | yes | +14.6% KV pool, -0.4% synthetic |
| M2 | FULL_DECODE_ONLY CUDA graphs at 4/8/16/24 + the lane count | yes | +6.1% KV pool, -0.3% synthetic |
| M1 + M2 | | | +20.4% pool: 2.73M -> 3.29M tokens over both engines (49 lanes fit at 66k) |
| M4 | `--gpu-memory-utilization 0.975` | yes | +5.7% pool; dropped: under eval120 it ran out of memory loading a Triton kernel at the first long prefill |

Synthetic = 48 lanes at fixed depth (16k for M1/M2/M4, 32k for ltk/p2p), same-box control. All four stacked on the
kernel session's box: 929.5 vs 838.3 tok/s (+10.9%, two neutral kernels included).

Dropped: NCCL_PROTO=Simple (the setting never reached vLLM's PyNccl communicators, so it was never tested; moot with
p2p), balanced expert placement (+0.1%), fused router and fused HC kernels (neutral), FlashInfer PCIe IPC all-reduce
(not in this FlashInfer build), MTP-1 on keep340 (per-lane gain outweighed by a 36% smaller pool; on REAP-256 it wins, see 24-Oct below), n-gram speculation (1.31-1.38
tokens per verify step offline, gate was ~1.8), pause-in-place admission (no gain at 48 or 64 lanes).

## KV census (per GPU, per engine)
- Per token: 12 QSA layers x 264 B (INT4 K+V for one 256-dim head, plus scales) + 12 indexer layers x 64 B (bf16
  compressed key, 4 tokens per state) = 3,936 B. FN has 2 KV heads, so under TP2 each GPU holds its own head: the
  main KV is not duplicated. Only the indexer key (1 MQA head) is held on both GPUs of a pair. Context parallelism
  (DCP) is therefore not a 2x lever, and QSA does not support it anyway.
- Per lane state: 36 GDN layers x 817 KB (conv + bf16 SSM) = 29.4 MB, PLE short-conv 184 KB, indexer raw-key ring 12 KB.
- Waste: vLLM 0.30 packs the pool block-outermost, and one block is the widest group's pages side by side: 12 indexer +
  12 QSA layers at 3,104 tokens = 12.2 MB. vLLM picks 3,104 so that one attention page covers one GDN state, then
  pads every state page to it. Each lane holds one block per state group (3 GDN groups, PLE, ring): 61 MB of blocks
  for 30 MB of state, plus ~6 MB of half-used tail block.
- Fix: plugin `ARC2_FNX_KV_BLOCK=<tokens>` (kv_block.py) sets a smaller attention block and leaves state pages
  unpadded; vLLM's own packing then splits GDN into more groups that fill their blocks. Same bytes per token, same
  kernels. Model at 7.05 GiB/GPU and 55k context: 26.9 lanes per engine at 3,104 -> 29.1 at 1,248 (+8%, 9 KV groups
  instead of 6) -> 29.6 at 832 (+10%, 12 groups). eval120 knobs: `FNX_ACC_KV_BLOCK`, `FNX_ACC_UTIL`.
- Result (23-Oct, w56b2 = w56m + block 1,248 at util 0.96): pool 3.52M vs 3.32M (+5.9%), steady 935.8 vs 920.2 tok/s,
  0 vs 4 preemptions, 24 vs 24 solved on the 63 outputs both completed. The greedy-text check could not be exact: the
  base server is not repeatable on its own (first-token logprobs differ between identical runs). Block 1,248 is in the
  s56k bundle and in every 24-Oct run below.

## What this means for the cap
Jack's 23-Oct finding (64k -> 80k cap adds ~10 solves per run at 9.5 solves/M) raises the KV of lanes that run long by
up to ~25%. Scaling w48m's 167% peak by 80/65 gives ~205%: an 80k cap at 48 lanes would just touch the pool limit with
M1 + M2 alone, and fit with the packing fix + M4 (~+14% by estimate). 56-64 lanes at 80k also need the next lever below.
The measured 80k runs are in "80k cap (24-Oct)" below.

## REAP-256 + MTP-1 (24-Oct)
Stack: the repair session's REAP keep-256 expert mask (`-rep`, keep256_reap.json) in place of keep340_tau. Fewer
experts free ~2.3 GiB per GPU for KV at the same util. Plus ltk + p2p + M1 + M2, block 1,248, util 0.96, and the MTP-1
drafter (`-mtp1`: runtime/mtp-int4-g32, with verify graphs at twice the lane count). r256k-mtp-l64 and r256k-l72 are
the main FN session's boxes; the others are this session's.

| run | lanes | KV setup | steady tok/s | preempt | solved / completed | solved/h |
|---|---|---|---|---|---|---|
| r256k-mtp-l64 | 64 | MTP-1, block 1,248 | 1,059.7 | 6 | 32 / 76 | 21.3 |
| r256k-mtp-ish-l64 | 64 | MTP-1, block 1,408 + indexer sharding | 1,024.8 | 0 | 28 / 82 | 18.7 |
| r256k-l72 | 72 | no MTP | 1,049.5 | 0 | 23 / 79 | 15.3 |
| r256k-mtp-ish-l72 | 72 | MTP-1, block 1,408 + indexer sharding | 862.3 | 22 | 25 / 80 | 16.7 |
| r256k-mtp2-l64 | 64 | MTP-2, block 1,248 | 876.3 | 31 | 26 / 35 (server died at minute 68) | - |

- Pools over both engines: mtp-l64 3.71M tokens, mtp-ish 4.02M, mtp2 3.44M, l72 (no MTP) 4.72M.
- On the 65 outputs the first four runs all completed: solved 26 / 22 / 18 / 22 (table order).
- At 64-72 lanes on REAP-256, KV no longer binds throughput; step compute does. 64 lanes with MTP-1 and 72 lanes without
  it both land at ~1,050 tok/s, and 72 lanes with MTP-1 falls to 862. Reaching 1500 tok/s needs cheaper steps (the
  kernel session's side), not more KV.
- MTP-2: mean acceptance length 2.03 (MTP-1 ~1.63), but its 3-token verify step costs more than it gains. The server
  died mid-run (illegal memory access, after 31 preemptions), which fits the hadacore odd-row bug found later (see
  the caveat under "80k cap").
- Why MTP costs KV: vLLM gives each GDN state group 1 + num_speculative_tokens state blocks per request, so MTP-1
  doubles the per-lane GDN state. The kernel session's profile puts usable context per lane at -38% under MTP-1, half
  of it from those extra state slots. On keep340 at 48 lanes (mtp48: 945.5 steady, 10 preemptions, 21 / 70 solved,
  14.0/h) that made MTP-1 a loss; REAP-256's larger pool absorbs it.
- Indexer sharding (`ARC2_FNX_INDEXER_SHARD=1`, indexer_shard.py, lossless): each GPU of a TP pair stores and scores
  half the indexer's compressed states (even / odd). The pair all-gathers its local top-k candidates and takes the
  top-k of the union. The GPU check (jobs/fnx_int8k/indexer_shard_check.py) matched stock selection exactly on decode,
  MTP decode and prefill at top-k 2,048 and 4,096. Indexer bytes per token per GPU halve (3,936 -> 3,552 B in all).
  Measured: +10.4% pool (52 -> 57 lanes fit at 66k on keep340, 48 lanes), -0.5% synthetic decode at 32k, ~-3% steady
  tok/s on eval120 at 64 lanes, and no preemptions. It needs an even state count per block: block 1,408. Leave it off
  at the 64k cap; turn it on when KV binds (80k cap).
- Verdict at the 64k cap: r256k-mtp-l64 (1,059.7 tok/s, 21.3 solved/h) is the best FN configuration so far.

Per-output CSVs: [fn-perout-e120-r256k-mtp64.csv](fn-perout-e120-r256k-mtp64.csv),
[fn-perout-e120-r256k-ish64.csv](fn-perout-e120-r256k-ish64.csv), [fn-perout-e120-r256k-l72.csv](fn-perout-e120-r256k-l72.csv),
[fn-perout-e120-r256k-ish72.csv](fn-perout-e120-r256k-ish72.csv).

## 80k cap (24-Oct)
Jack's 64k -> 80k cap on the REAP-256 + MTP-1 64-lane stack above, with and without indexer sharding.
`FNX_ACC_MAX_TOKENS=81920` (client --max-tokens; server max-model-len 98,304), preemption log on.

| run | cap | steady tok/s | preempt | solved / completed | solved/h | capped |
|---|---|---|---|---|---|---|
| r256k-mtp-l64 | 64k | 1,059.7 | 6 | 32 / 76 | 21.3 | 35 |
| r256k-mtp-ish-l64 | 64k | 1,024.8 | 0 | 28 / 82 | 18.7 | 35 |
| r256k-mtp-cap80-l64 (block 1,248) | 80k | 932.1 | 45 | 30 / 72 | 20.0 | 24 |
| r256k-mtp-cap80-ish-l64 (block 1,408 + sharding) | 80k | 911.9 | 26 | 33 / 57 | 22.0 | 16 |

- KV binds again at 80k: the pool is full from minute 40 (unsharded) and minute 50 (sharded).
- Solves from outputs that ran past 65,536 tokens: 3 of 32 (unsharded), 5 of 23 (sharded).
- On the 51 outputs all four runs completed: solved 26 / 21 / 23 / 30 (table order). Sharded at 64k vs sharded at 80k
  on their 54 shared outputs: 23 vs 32.
- Verdict (single runs; solve counts move by 4-5 between identical runs): the 80k cap with sharding gave the best
  solved/h and the most shared solves, at ~14% lower tok/s. With the 80k cap, turn sharding on (block 1,408); at 64k,
  leave it off.
- Time: the real run gives FN ~6.1 h after NVARC ([fn-tail-time.md](fn-tail-time.md)). At ~1,000 tok/s an 80k cap on
  the 172 outputs needs ~9.5M tokens (~2.6 h), so it fits.
- Caveat: these runs predate the kernel session's fix for vLLM's hadacore in the INT4 KV write
  (`ARC2_FNX_HADA_PAD=128`). Unpadded, a step with an odd token count (a prefill tail, a recompute after preemption)
  can write one bad KV token or crash. The unsharded 80k run's 45 preemptions gave it more such steps than the sharded
  run's 26, so part of the sharded run's accuracy edge may come from that. A rerun of both with the fix would settle it.

Per-output CSVs: [fn-perout-e120-r256k-cap80.csv](fn-perout-e120-r256k-cap80.csv),
[fn-perout-e120-r256k-cap80ish.csv](fn-perout-e120-r256k-cap80ish.csv).

## Rolling window at the 64k cap (24-Oct)
Son's question: when an output reaches the 64k cap, can it keep thinking on a compressed context (the prompt + the
first 2k + the last 10k reasoning tokens) instead of holding the full context's KV?

Test (box arc2fnx-rwtest-1024, $3.24): the 35 outputs that ran to the 65,536 cap in the 24-Oct REAP-256 + MTP-1 run
at 64 lanes (keep256_reap experts, ltk + p2p + M1 + M2, 1,248-token KV block; 1,059.7 steady tok/s, 32 / 76 solved),
each continued for up to 16,384 more tokens on the same served model, in two arms. A continuation still thinking at
its limit then gets direct_arm's forced-answer phrase and 2,048 tokens to answer. Script
jobs/fnx_acc_k340/rolling_window_test.py (fnx_acc.py `FNX_ACC_RWTEST`).

| arm | context at resume | answered on its own | solved | solved incl. forced | new tokens | solves/M |
|---|---|---|---|---|---|---|
| full: prompt + all 64k reasoning (what an 80k cap gives the same output) | 70.9k | 8 | 5 | 7 | 520k | 13.5 |
| compressed: prompt + first 2k + a gap line + last 10k | 17.4k | 5 | 2 | 4 | 541k | 7.4 |

- Compressed never solved an item that full missed. It needed the forced answer on 2 that full solved on its own
  (7666fa5d, dd6b8c4b), and missed 80a900e0 (a wrong answer after 5.3k tokens), 71e489b6 and 8698868d.
- Full context's 13.5 solves/M (forced answers included) matches Jack's 64k -> 80k figure from his 96k box on Son's
  stack (33 -> 43 solved, 13.5/M).
- Two fresh 80k-cap eval120 runs on the same stack (unsharded, and with indexer sharding) sampled the same 35 items
  again: 4 / 29 and 4 / 22 of the ones they completed were solved, mostly by different outputs that ended under 65k.
  They are a per-item reference, not the same outputs.
- Forcing an answer at the limit added 2 solves in each arm. The eval120 client leaves length-capped outputs unparsed
  (35 at the 64k cap, 24 and 16 in the two 80k runs).
- Verdict: compressing at 64k loses about half of the 64k-80k solves. Keep the full context (an 80k cap); a rolling
  window is not worth building for this range.
- Caveat: run before the INT4-KV hadacore odd-row fix (`ARC2_FNX_HADA_PAD=128`, from the kernel session). Both arms
  shared one server, so the comparison holds; absolute solve rates may read slightly low.

Per-item CSV: [fn-rwtest-r256k-mtp-l64.csv](fn-rwtest-r256k-mtp-l64.csv) (task, test_index; per arm: outcome, context,
finish, new tokens; cap80 / cap80ish: finish, completion tokens and solved / wrong in the fresh 80k runs).

## Next KV levers
- Done: indexer sharding (see "REAP-256 + MTP-1" above).
- Not started, rounding-level: GDN spec-state compaction under MTP. Keep one state slot per GDN group and, for draft
  positions, only the token's small update inputs (~12 KB per layer instead of a 786 KB state); apply an accepted
  draft's update at the start of the next step. ~+15% pool under MTP-1, ~+30% under MTP-2. Needs changes in vLLM's GDN
  spec path and scheduler.
- Lossy, waiting on Son: FP8 indexer keys (~+10%; an earlier INT4-KV + FP8-indexer combination corrupted mixed-length
  prefills and would need that bug fixed), 8-bit GDN state (~+5% at 55k).

Downloads on Son's PC: D:\codex-work\arc2-vllm-fnx\out\e120-c48-final, e120-w48m-final, e120-w56m-final,
e120-w64m-final, e120-w64m-cut1, phaseb-final, e120-w56b2-final, e120-mtp48-final, e120-r256k-mtp-l64-kvview,
e120-r256k-mtp-ish-l64-final, e120-r256k-mtp-ish-l72-final, e120-r256k-mtp2-final, e120-r256k-mtp-cap80-l64-final,
e120-r256k-mtp-cap80-ish-l64-final; rolling window D:\codex-work\arc2-dl\rwtest-final.
