# Flash-Next on 4x L4: DP2 x TP2 + EP4 serves 1.3-1.4x TP4's decode tok/s at the 64k cap (lossless)

Son, 20-Oct-2026. Stock vLLM 0.30, our INT4 stack, measured on 4x L4 Spot boxes.
- **INT4 stack:** INT4 dense + HC up, `int4_per_token_head` QSA KV, FP8 indexer cache, util 0.96.
- **The 64k cap:** 59k-token prompts + 8k generation, lanes = the KV-pool fit, decode tok/s while every lane is resident.

Code: `flashnext_vllm/` (`dp_tp_moe.py`, `oom_margin.py`, `jobs/fnx_dp2/`).

> **Correctness caveat, found after these runs.** On our stack, INT4 QSA KV (`int4_per_token_head`) combined with the
> FP8 indexer cache (`indexer_kv_dtype: fp8`) corrupts some requests in prefill steps that mix different query lengths.
> This affects TP4 as much as DP2. Every tok/s figure below ran that combination: the speeds stand, but outputs at
> those lane counts may be wrong. Until it is fixed, serve INT4 KV with the BF16 indexer cache. See
> [Correctness caveat](#correctness-caveat-int4-kv-x-fp8-indexer-under-mixed-prefill).

## Result

| Model | Layout | KV pool (tokens) | Lanes | Decode tok/s, window | Engine steady | Per lane |
|---|---|---|---|---|---|---|
| keep-384 (speed mask) | TP4 (box A) | 1,303,596 | 17 | 373.6 | 388.2 | 22.0 |
| keep-384 (speed mask) | **DP2 x TP2 dp**, indexer cap 128 (box B; uncapped on box A: 534.3 / 549.5) | 2,391,178 | 32 | **537.6** | 548.1 | 16.8 |
| keep-384 (speed mask) | DP2 x TP2 sp (box A) | 2,237,080 | 30 | 475.3 | 481.8 | 15.8 |
| keep-340 uneven (`masks/cap/keep340_tau.json`) | TP4 (Son's lanes box) | - | 20 | 433 | - | 21.7 |
| keep-340 uneven | **DP2 x TP2 dp**, indexer cap 128 (box C) | 2,874,726 | 39 | **547.5** | 580.8 | 14.0 |

- **keep-384:** +43-44% aggregate decode over TP4 at each layout's own fit; the pool is 1.84x.
  - Box A ran TP4, dp and sp together: dp was +43% there.
- **keep-340 uneven:** +26% (window) / +34% (engine steady) over TP4's 433 at 20 lanes. This is our best quality/speed
  point so far: top-20 KL 0.0084 vs keep-512 INT4 (your prune25: 0.0069; floor 0.0054).
- **Per lane, DP2 is ~24% slower:** each engine runs a step on 2 GPUs instead of 4. It wins on lanes, so hold the
  lane count at the fit.
- **Notes on the rows:**
  - "Window" is the metrics window from all-resident to the first finish. "Engine steady" is vLLM's own 10 s
    log lines with every lane running and no prefill, summed over the DP engines.
  - The keep-340 window held one preempted lane's re-prefill, so its engine steady is the cleaner number.
  - The keep-384 rows use a speed-only 384 mask, not your prune25. Decode speed hardly depends on which 384 experts
    are kept.

## Why it helps

- QSA has 2 KV heads. Under TP4 each head is stored on 2 ranks, and the indexer cache on all 4.
- DP2 x TP2 + EP4 stores each token's KV on 2 GPUs instead of 4. The routed experts stay split 4 ways, so only the
  dense weights double: 14.56 GiB/GPU vs 13.92 at keep-384.
- So the box holds ~1.8-2x the tokens, about 2x the lanes at 64k.

## What stock vLLM 0.30 refuses, and the plugin

- vLLM turns on sequence-parallel MoE (`ParallelConfig.use_sequence_parallel_moe`) whenever DP > 1, TP > 1 and EP
  combine with the `allgather_reducescatter` all2all backend, the only one without NVLink or DeepEP.
- Qwen4Exp then raises `NotImplementedError("Qwen4Exp HC does not support sequence-parallel MoE")`.
- The conflict is with vLLM's whole-layer SP scheme (reduce-scattered attention, token-sharded residual), which the
  delayed HC combine and PLE don't fit.
- The MoE block itself is fine either way.
- `arc2_fnx_plugins/dp_tp_moe.py` (env `ARC2_FNX_DPTP_MOE`, registered in the plugin `__init__`):

  | Mode | What it does | Use |
  |---|---|---|
  | `dp` | SP-MoE off: MoE all-gather/reduce-scatter over the DP pair, then the stock TP all-reduce. The shared expert stays TP-sharded. | Faster, with a bigger pool |
  | `sp` | Keeps vLLM's SP-MoE and lifts the Qwen4Exp guard. The MoE block chunks and gathers its replicated input itself. | - |

- Both modes are lossless: the same expert sums in a different order.
- Teacher-forced replay vs TP4 (12 prompts at 1.5k / 6k / 20k, 146,651 positions):

  | Comparison | mean \|dlogp\| | Argmax agreement |
  |---|---|---|
  | DP2 sp vs TP4 | 0.209 | 0.946 |
  | DP2 dp vs TP4 | 0.235 | 0.938 |
  | TP4 vs itself (4 vs 1 concurrent) | 0.205 | 0.946 |

  The INT4 stack's batch variance is that large on its own, so this rules out wrong sums but can't show bit-closeness.
  Most of that 0.205 floor turned out to be the INT4 KV x FP8 indexer corruption below. A clean config batches at
  ~0.005 top-20 KL, so a DP2-vs-TP4 recheck on INT4 KV + BF16 indexer would be much tighter.

## Correctness caveat: INT4 KV x FP8 indexer under mixed prefill

Found by Son's batch-isolation boxes on 20-Oct, after the DP2 runs above. Root cause still open.

What a block-size sweep with a KV block-ownership check showed:
- **KV block size is not the trigger.** Four at once stays corrupted at `--block-size` 2048 and 1600 too, with 1.4-2.1%
  of positions off by > 2 nats. So `--block-size` is no workaround.
- **No KV block is double-owned.** The ownership check logged 0 violations over ~3,000 schedule steps.
- **It is deterministic.** The same request order corrupts the same position: one trace at token 4007, on three runs.
  So it is a computation bug in mixed-length prefill steps with INT4 KV + FP8 indexer, not a race or an allocator
  bug.

The next probe is a per-layer diff at the first bad step.

- **Symptom:** identical inputs get different outputs depending on their batch slot. With 4 copies of a trace sent
  together:
  - 3 of 20 copies went wrong, 1-3% of positions off by more than 2 nats;
  - the other 17 match the one-at-a-time pass exactly;
  - 4 at once vs 1 at a time gives top-20 KL 0.05-0.12.
  A bad request stays bad from its onset to the end.
- **Trigger:** a prefill step whose requests have different query lengths, e.g. three requests on a 58-token final
  chunk next to one on a 256-token chunk. Uniform lockstep steps are clean, and pure decode steps are untested. Real
  serving mixes chunk lengths whenever several prompts prefill at once.
- **Needs both pieces.** Each alone is batch-clean (top-20 KL, 4 at once vs 1 at a time):

  | KV | Indexer cache | Top-20 KL |
  |---|---|---|
  | `int4_per_token_head` | BF16 | 0.0048 |
  | BF16 | FP8 | 0.0017 |
  | `int4_per_token_head` | FP8 | **0.05-0.12** |

  Dense precision (BF16 / INT8 / INT4) doesn't matter. `--no-async-scheduling` doesn't help.
- **Until fixed:**
  - Serve INT4 KV with the BF16 indexer cache: drop `--attention-config '{"indexer_kv_dtype":"fp8"}'`.
  - At block size 1552, a KV block is 6.11 MB instead of 5.51 MB, so the pool and lanes shrink by roughly 10%.
  - DP2 x TP2 keeps its advantage over TP4 either way, since both layouts pay the same.
- **Effect on this doc:** the tok/s numbers are speed measurements and stand. The 0.205 replay floor is mostly this bug.

## Required with DP2 (and worth setting on TP4): `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`

- **The failure:** at DP2's fit, a lane preempted at ~65k context got re-prefilled, and a rank died of CUDA OOM in
  `qsa_select_paged_prefill -> _prefill_logits` (338 MiB asked, 327 MiB free).
- **Why:** those fp32 indexer logits are chunked under `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (default 512). vLLM's
  startup memory profile uses a short context, so it never reserves this transient. TP4 at an 8192 chunk has the
  same unreserved transient per rank.
- **The fix:** capping the env at 128 bounds it at any context or chunk. It only splits the indexer's query loop, so
  it's lossless, and pool and speed are unchanged: 2,391,178 / 537.6 vs 2,396,492 / 534.3.
- **Verified:**
  - The fit level ran to completion, 32/32 requests and 0 errors.
  - An over-admitted 36-lane level ran 20 min with 0 errors.
  - 6 preemptions recomputed 63-68k tokens each, with the engines alive throughout.
- **Measured headroom** at that allocation (`oom_margin` probe, 4 ranks, ~20k calls each):
  - The largest request is now 128 MiB.
  - The minimum margin is 401-408 MiB, counting PyTorch's cached spare.
  - Device-free alone dipped to 43-161 MiB. The capped requests reuse a cached 128 MiB block.
  - A cap of 64 would halve it again (untested).

## Recipe (DP2 x TP2, dp)

The full argv is the "full" config's `fnx_server_argv(..., dp=2)` in `flashnext_vllm/jobs/fnx_boot/fnx_boot.py`.
These are what change against TP4:
```
env:  ARC2_FNX_DPTP_MOE=dp  VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
      (+ ARC2_FNX_PER_LAYER_EXPERTS=1 for an uneven mask such as keep340_tau)
argv: --tensor-parallel-size 2 --data-parallel-size 2   (instead of --tensor-parallel-size 4; keep --enable-expert-parallel)
      --max-num-batched-tokens 4096                     (per engine; TP4 uses 8192)
      --max-num-seqs <= 32                              (per engine)
      --engram-config '{"cpu_offload": true}'           (dp_shared_memory is a no-op for Qwen4Exp)
      --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, <lanes per engine, +-2>]}'
```
Everything else is unchanged from TP4's "full" config: util 0.96, `int4_per_token_head` KV, the FP8 indexer cache,
Marlin MoE, `ARC2_FNX_QSA_FP8KV=1`, `ARC2_FNX_QUANT_HC=1` and `VLLM_PLE_CPU_OFFLOAD=1`. `fnx_dp2.py` runs exactly this.
Until the INT4 KV x FP8 indexer bug is fixed, drop the FP8 indexer cache (BF16 indexer, ~10% smaller pool); see the
caveat above.

- **Chunk 4096 per engine:** at 8192, a DP2 engine's activation peak per GPU is ~2x TP4's (half the GPUs, and the
  MoE dispatch gathers both engines' tokens). That ate the KV budget (pool 1.08M) and OOMed in the indexer at 59k.
  The box still prefills 8192 tokens per step: the 32 x 59k first wave took 481 s, vs 350 s for TP4's 17 lanes.
- **Graph sizes are per engine.** Capture only what is used: 15 sizes cost 0.82 GiB/GPU, exact sizes 0.42.
- **Hold lanes at the fit.** 36 lanes on a 32-lane fit fell to 406.6 tok/s from recompute churn.
- **Prompts as served are ~64k tokens** (the 59k target plus the chat template). So every layout's fit level ends at
  97-100% KV with 1-2 preemptions. The same is true for every layout, so the comparisons hold.
- **Host RAM:**
  - Qwen4Exp's PLE ignores `dp_shared_memory`, so each DP engine pins its own TP-sharded copy of the 47.7 GB FP8
    table: 2 copies for DP2. That's 34.6 GiB RSS per worker, 128 GiB Shmem, and 41 GiB still available on a 188 GB box.
  - DP4 (4 copies) does not fit.
  - The Kaggle fast-load path is TP4 today. DP2 on Kaggle (186 GB cgroup) is untested.
  - `embedding_across_dp: true` would keep a single copy, at the cost of per-step DP gathers.
- **`sp` mode** replicates the shared expert (+0.21 GiB/GPU) and is ~5% slower per lane. Use `dp`.

## Files and rerun

- `flashnext_vllm/fnx/plugins/arc2_fnx_plugins/`:
  - `dp_tp_moe.py` (the layout);
  - `oom_margin.py` (`ARC2_FNX_OOM_MARGIN=<dir>`, observation only);
  - the `__init__` hooks.
- `flashnext_vllm/jobs/fnx_dp2/`:
  - `fnx_dp2.py`, the box job;
  - `dptp_selfcheck.py`, which checks the plugin against the installed vLLM;
  - `summarize_dp2.py`, the tables above, including engine steady and margins;
  - `test_dp_tp_moe_stub.py`, a CPU stub test.
- `flashnext_vllm/masks/cap/keep340_tau.json` and `flashnext_vllm/masks/keep384_speedonly.json`.

The keep-340 measurement, on your arc2-jobs key:
```
cd flashnext_vllm && python jobs/fnx_dp2/make_bundle.py
python ../tools/arc2jobs/boxjobs.py submit-box --client-key fnx-dp2-k340 --dir jobs/fnx_dp2/_bundle --entry run.sh \
  --network --hours 1.5 --env FNX_DP2_PLAN=verify --env FNX_DP2_VERIFY_384=0 --env FNX_DP2_POOL_HINT_340=2874726 \
  --env FNX_DP2_REPLAY=0 --env FNX_DP2_MODES=dp --env FNX_DP2_DIAG=1 --env FNX_DP2_INDEXER_MB=128 --env BUDGET_SECONDS=4800
python ../tools/arc2jobs/boxjobs.py download fnx-dp2-k340 ./out && python jobs/fnx_dp2/summarize_dp2.py ./out
```
That's about 75 min, including the 125 GB checkpoint download. `FNX_DP2_PLAN=fit64` runs probe -> fit for each mode
-> TP4 at the fit on one box.
