# Flash-Next on 4×L4: start here (fastest config, 21 Oct 2026)

**Fastest config with quality checked: keep-340 uneven, DP2×TP2 + EP4 on vLLM 0.30, our INT4 stack.**
It runs **547.5 tok/s with 39 lanes at the 64k cap** (580.8 engine steady), with top-20 KL **0.0084** against the
unpruned 512-expert model (noise floor 0.0054). Your 27B serving on the same boxes ran 308 tok/s over 90 minutes,
so this is about 1.8× the throughput.
**On the corruption-safe BF16 indexer cache (serve this way, see the caveats) it measured 536.2 tok/s at 34 lanes**
(`arc2fnx-dp2i3-k340-1020b`), only 2% below the FP8-indexer number.

The code is already in this repo: [`flashnext_vllm/`](flashnext_vllm/README.md). It was re-synced on 21 Oct (int3 jobs at 8a38780) to Son's
tree at `fnx` 75148ab: the INT3 tool and job, the indexer-cap default, the corruption probe tools. This page tells
you what to run.

## Every prune level we measured

4×L4, 64k cap (59k-token prompts plus 8k generated), lanes = the KV-pool fit, decode tok/s while every lane is resident.

| Experts kept | Best layout | Lanes | tok/s | TP4 tok/s (lanes) | KL vs keep-512 | Mask |
|---|---|---|---|---|---|---|
| **340, uneven** | **DP2×TP2** | **39** | **547.5** | 433 (20) | **0.0084** | `masks/cap/keep340_tau.json` |
| 384 (your prune25) | DP2×TP2 | 32 | 537.6 | 365–374 (16–17) | 0.0069 | `masks/keep384_jack.json` |
| 256 | TP4* | 29–30 | 571–598 | | 0.016 even / 0.026 uneven | speed mask |
| 200 | TP4* | 35 | 599 | | not measured | speed mask |
| 152 | TP4* | 41 | 672 | | not measured; its 16k test text looked degenerate | speed mask |
| 104 | TP4* | ~41–46 | 642 | | not measured | speed mask |

\* DP2×TP2 not run below 340. The TP4 rows below 340 used speed-only masks, not the KL masks.

Where the numbers come from: the DP2×TP2 rows are boxes C (keep-340) and B (keep-384) in
[flash_next_dp2_tp2_20261020.md](docs/experiments/flash_next_dp2_tp2_20261020.md). Every row above ran the **FP8
indexer cache**, which has the corruption bug (first caveat).

**On the corruption-safe cache (INT4 KV + BF16 indexer), measured 21 Oct:**
- **keep-340 uneven DP2×TP2: 536.2 tok/s at 34 lanes** (engine steady 549.4, 15.8 per lane, 385 s window).
  - KV pool 2,545,276 tokens (1,272,638 per engine) vs 2.87M / 39 lanes with the FP8 indexer: -11% pool, but only
    -2% tok/s (-5% engine steady).
  - 34 of 34 requests done, 0 errors, 2 preemptions; server ready in 700 s.
  - Box `arc2fnx-dp2i3-k340-1020b`, INT4 arm.
  - **This is the number to plan with:** the same recipe as below, minus the FP8 indexer flag.
- **Free TP4 gain:** 4096-token prefill chunks + util 0.94 + the indexer cap (all now defaults in `fnx_boot.py`) took
  keep-384 TP4 from 1.19M to **1.41M pool, 16 → 19 lanes, 364.8 → 392.7 tok/s** (`arc2fnx-mtpsweep-k384-1020a`). The
  DP2 runs already used 4096 chunks and the cap.

## Run it

1. **Mask and build.** Prune with `masks/cap/keep340_tau.json` (uneven, so set `ARC2_FNX_PER_LAYER_EXPERTS=1`), then
   INT4 dense / QSA / HC-up with `arc2vllm/requant_dense.py --clip`. The box job `jobs/fnx_dp2/fnx_dp2.py` does all of it.
2. **Serve.** Start from the "full" config, `fnx_server_argv(..., dp=2)` in `jobs/fnx_boot/fnx_boot.py`:
   ```
   env:  ARC2_FNX_DPTP_MOE=dp  VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128  ARC2_FNX_PER_LAYER_EXPERTS=1
         ARC2_FNX_QSA_FP8KV=1  ARC2_FNX_QUANT_HC=1  VLLM_PLE_CPU_OFFLOAD=1
   argv: --tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel
         --kv-cache-dtype int4_per_token_head       (and NO --attention-config '{"indexer_kv_dtype":"fp8"}', see below)
         --max-num-batched-tokens 4096              (per engine)
         --max-num-seqs <= 32                       (per engine; hold lanes at the fit, 36 on a 32 fit fell to 406.6)
         --engram-config '{"cpu_offload": true}'
         --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, <lanes per engine, +-2>]}'
         --gpu-memory-utilization 0.96, Marlin MoE
   ```
3. **Reproduce the number on our 4×L4 boxes** (your arc2-jobs key; about 75 min including the 125 GB download):
   ```
   cd flashnext_vllm && python jobs/fnx_dp2/make_bundle.py
   python ../tools/arc2jobs/boxjobs.py submit-box --client-key fnx-dp2-k340 --dir jobs/fnx_dp2/_bundle --entry run.sh \
     --network --hours 1.5 --env FNX_DP2_PLAN=verify --env FNX_DP2_VERIFY_384=0 --env FNX_DP2_POOL_HINT_340=2874726 \
     --env FNX_DP2_REPLAY=0 --env FNX_DP2_MODES=dp --env FNX_DP2_DIAG=1 --env FNX_DP2_INDEXER_MB=128 --env BUDGET_SECONDS=4800
   python ../tools/arc2jobs/boxjobs.py download fnx-dp2-k340 ./out && python jobs/fnx_dp2/summarize_dp2.py ./out
   ```
   This box job measures the config as published (FP8 indexer). See the first caveat.
4. **On Kaggle.** The fast-load path loads keep-384 in 192 s, but it is TP4 today (`jobs/fnx_kaggle_load/`). For
   keep-340 on DP2×TP2, the overlay has to be rebuilt for the keep-340 mask and started with the DP2 argv. Two copies
   of the PLE table fit in Kaggle's 186 GB, but this is untested. The Kaggle datasets and notebooks we built are private
   to `sonphamorg`: we share them, or you rebuild them from that README.

## Caveats

- **Serve with the BF16 indexer cache.** INT4 KV with the FP8 indexer corrupts some requests when they share prefill
  steps: 4 at once vs 1 at a time, **1.68%** of positions move by more than 2 nats. The root cause is still open. What
  the probe box (`arc2fnx-probe-1020a`, per-layer row fingerprints) settled:
  - **It needs INT4 KV.** FP8 KV + FP8 indexer is clean (1 position of 297k), but its pool is half of INT4's.
  - **It is not our fused INT4 paths.** With `ARC2_FNX_INT4_FUSED_RHT=0 ARC2_FNX_INT4_FOLD=0` it still corrupts 1.85%.
  - **It is not KV block geometry or a shared block.** `--block-size` 2048 and 1600 still corrupt, and a block-ownership
    check logged 0 violations (`arc2fnx-blocksweep-1020a`).
  - **It is deterministic.** The same request order corrupts the same positions.
  - **It enters at the first QSA layer (layer 3).** In each bad step that layer's attention output leaves its
    1-at-a-time twin by up to 2.2x its norm, while every layer before it is at noise. Whole 256-token chunks go bad at
    once, so suspect K/V or indexer state written for that request in an earlier step.
  - **The BF16 indexer cuts it about 120x but not to zero:** 42 positions of 297k (0.014%), all in one trace.
    batchpair's pair measured top-20 KL 0.0048 there.
  - The BF16 indexer costs about 11% of the pool (34 lanes instead of 39, measured above).

  Details: [flash_next_dp2_tp2_20261020.md](docs/experiments/flash_next_dp2_tp2_20261020.md).
- **The INT4 dense layers are the stack's main quality cost:** top-20 KL 0.126 against BF16. INT8 dense brings it to
  0.0056 but costs 13.6% speed and 2 lanes (TP4). Prune KL above is measured within the INT4 stack.
- **The INT4 stack is not deterministic run to run** (even eager and serial). Subtract its own repeat floor from any KL.
- **MTP doesn't pay at 64k on this stack:** the drafter costs lanes.
  - TP4 keep-384 sweep, one box (`arc2fnx-mtpsweep-k384-1020a`):
    | Arm | Lanes | tok/s | Acceptance per position |
    |---|---|---|---|
    | no MTP | 19 | 392.7 | - |
    | MTP-1 | 14 | 403.6 | 0.77 |
    | MTP-2 | 13 | 362.4 | 0.77 / 0.51 |
    | MTP-3 | 12 | 368.4 | |
  - On DP2, MTP-2 ran 292 tok/s at 16 lanes (the pool halves).
  - Our whole-run acceptance is well below yours (3.4-3.67 at MTP-3). That run was on the FP8-indexer stack, where
    the drafter's own QSA layer has the same INT4 KV + FP8 indexer. A diagnosis box on clean stacks is in flight.
- **3-bit experts on vLLM need no plugin.** vLLM 0.30's INC loader serves auto-round MoE layers whose `extra_config`
  says 3 bits through humming (`HummingMoEMethod`), and keeps 4-bit layers on Marlin.
  - **The overlay is built offline.** `arc2vllm/requant_experts.py SRC OUT --layers 6-23,40-43 --clip --device cuda`
    requantizes the checkpoint's own INT4 experts to INT3 g128 (MSE-clipped scales, GPTQ 3-bit layout) and adds the
    config keys.
  - On keep-340 it saved **4.89 GB, 1.22 GB per GPU**, error vs INT4 0.185, in 242 s.
  - The DP2 harness then predicts the pool at **2.54M -> 3.12M tokens, 34 -> 42 lanes** on the BF16 indexer. That's a
    prediction from the receipt, not a measurement.
  - **Why our three int3 runs failed** (all fixed in the snapshot; INT3 is still unmeasured):
    - the uneven mask needs `prune_experts.py --allow-uneven`;
    - humming's NVRTC dies with `failed to open libnvrtc-builtins.so.13.0` unless the venv's `nvidia/.../lib` dir that
      holds that file is on `LD_LIBRARY_PATH` for the server;
    - the first version of that fix searched `Path(venv/bin/python).resolve()`. resolve() follows the venv's python
      symlink to the system interpreter and finds nothing. Search the venv dir itself (`jobs/fnx_dp2` cd278d8 also
      dlopens the library first, so a miss costs seconds, not a server boot).
  - **Lining up with your SGLang run (`b3dab31f`):**
    - Your int4 177 vs int3 384 at 19 streams is mostly humming's MoE kernel vs SGLang's GPTQ-Marlin.
    - On vLLM, Marlin int4 already gives **392.7 tok/s at 19 lanes** (keep-384 TP4 above), and MoE is ~18% of our
      64k step. So here int3's value is the freed memory (lanes), not kernel speed.
    - Your +5 GB/rank comes from requantizing at load. Writing INT3 offline frees memory instead.
- **Host-RAM embedding** (`ARC2_FNX_EMBED_HOST=1`, `37b99cb6`): +6.9% pool, +1 lane at 384, same speed, lossless.

## Still open (21 Oct)

- **The corruption's root cause.** Next probe: dump the layer-3 selection sets and read back the corrupted request's
  cached INT4 K/V around its first bad step.
- **INT3 measured on DP2 and TP4** with the fixes above (predicted 34 -> 42 lanes on DP2).
- **MTP on a clean stack** (diagnosis box in flight).

Questions: ask Son.
