# Flash-Next on 4×L4: start here (fastest config, 21 Oct 2026)

**Fastest config with quality checked: keep-340 uneven, DP2×TP2 + EP4 on vLLM 0.30, our INT4 stack.**
It runs **547.5 tok/s with 39 lanes at the 64k cap** (580.8 engine steady), with top-20 KL **0.0084** against the
unpruned 512-expert model (noise floor 0.0054). Your 27B serving on the same boxes ran 308 tok/s over 90 minutes,
so this is about 1.8× the throughput.

The code is already in this repo: [`flashnext_vllm/`](flashnext_vllm/README.md). This page tells you what to run.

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

- **Serve with the BF16 indexer cache.** INT4 KV with the FP8 indexer corrupts some requests in prefill steps that
  mix different lengths (3 of 20 identical copies went bad). The root cause is still open. The BF16 indexer is clean
  (4-at-once top-20 KL 0.0048) and costs about 10% of the pool, so expect about 35 lanes instead of 39. The speeds
  above were measured with the FP8 indexer. Details: [flash_next_dp2_tp2_20261020.md](docs/experiments/flash_next_dp2_tp2_20261020.md).
- **The INT4 dense layers are the stack's main quality cost:** top-20 KL 0.126 against BF16. INT8 dense brings it to
  0.0056 but costs 13.6% speed and 2 lanes (TP4). Prune KL above is measured within the INT4 stack.
- **The INT4 stack is not deterministic run to run** (even eager and serial). Subtract its own repeat floor from any KL.
- **MTP doesn't pay at 64k:** the drafter halves the KV pool. On DP2, MTP-2 ran 292 tok/s at 16 lanes, below plain TP4.
- **3-bit experts:** both of our int3 runs failed before measuring (a prune-step error on TP4, a server crash on
  DP2). Your SGLang run (`b3dab31f`) is the only int3 number. On keep-340, int3 on your layers 6-23 and 40-43 would
  free about 1.14 GiB per GPU, an estimated +8 lanes on DP2 (~47).
- **Host-RAM embedding** (`ARC2_FNX_EMBED_HOST=1`, `37b99cb6`): +6.9% pool, +1 lane at 384, same speed, lossless.

Questions: ask Son.
