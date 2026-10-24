# Flash-Next on 4x L4: throughput and KV capacity, 23-Oct, from the FN lever session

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
| M4 | `--gpu-memory-utilization 0.975` | yes | +5.7% pool; boots, not yet run under load |

Synthetic = 48 lanes at fixed depth (16k for M1/M2/M4, 32k for ltk/p2p), same-box control. All four stacked on the
kernel session's box: 929.5 vs 838.3 tok/s (+10.9%, two neutral kernels included).

Dropped: NCCL_PROTO=Simple (the setting never reached vLLM's PyNccl communicators, so it was never tested; moot with
p2p), balanced expert placement (+0.1%), fused router and fused HC kernels (neutral), FlashInfer PCIe IPC all-reduce
(not in this FlashInfer build), MTP-1 (per-lane gain outweighed by a 36% smaller pool), n-gram speculation (1.31-1.38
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
- Fix under test: plugin `ARC2_FNX_KV_BLOCK=<tokens>` (kv_block.py) sets a smaller attention block and leaves state
  pages unpadded; vLLM's own packing then splits GDN into more groups that fill their blocks. Same bytes per token,
  same kernels. Model at 7.05 GiB/GPU and 55k context: 26.9 lanes per engine at 3,104 -> 29.1 at 1,248 (+8%, 9 KV
  groups instead of 6) -> 29.6 at 832 (+10%, 12 groups). Box arc2fnx-kvpack-1023 (running) measures pool and decode
  speed per block size and checks greedy text at 4k/8k/16k context against the base arm, which must match exactly.
  eval120 knobs: `FNX_ACC_KV_BLOCK`, `FNX_ACC_UTIL`.

## What this means for the cap
Jack's 23-Oct finding (64k -> 80k cap adds ~10 solves per run at 9.5 solves/M) raises the KV of lanes that run long by
up to ~25%. Scaling w48m's 167% peak by 80/65 gives ~205%: an 80k cap at 48 lanes would just touch the pool limit with
M1 + M2 alone, and fit with the packing fix + M4 (~+14% by estimate). 56-64 lanes at 80k also need the next lever below.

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
- Lossless: shard the indexer's compressed keys by token across the TP pair (each rank stores half, scores its half,
  exact top-k merge of the candidates): 768 -> 384 B/token/GPU of indexer keys (~+10% lanes), and it halves indexer
  scoring per rank.
- Lossy, waiting on Son: FP8 indexer keys (~+10%; an earlier INT4-KV + FP8-indexer combination corrupted mixed-length
  prefills and would need that bug fixed), 8-bit GDN state (~+5% at 55k).

Downloads on Son's PC: D:\codex-work\arc2-vllm-fnx\out\e120-c48-final, e120-w48m-final, e120-w56m-final,
e120-w64m-final, e120-w64m-cut1, phaseb-final; rolling window D:\codex-work\arc2-dl\rwtest-final.
