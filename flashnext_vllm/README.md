# Flash-Next on stock vLLM 0.30: fast, lossless Kaggle 4x L4 load (Son, 20-Oct-2026)

Jack's prune25 (keep-384) served on our INT4 vLLM stack: **191.9 s from notebook cell start to a served
completion** on a real offline Kaggle 4x L4 notebook. The SGLang C25 path took ~53 min.

- Without the compile-cache pack the same path takes 562 s.
- Stock vLLM's own loader takes 39 min for the weights alone on Kaggle.
- Details, phase table and every lever: [docs/experiments/flash_next_kaggle_fast_load_20261020.md](../docs/experiments/flash_next_kaggle_fast_load_20261020.md).

**20-Oct update: DP2 x TP2 + EP4 serving.** At the 64k cap it decodes 1.3-1.4x TP4's tok/s on 4x L4.
- keep-384: 537.6 at 32 lanes vs 373.6 at 17.
- keep-340 uneven: 547.5 at 39 lanes vs 433 at 20.

It's lossless. It needs `ARC2_FNX_DPTP_MOE=dp` and `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`; the indexer cap is
worth setting on TP4 too.

**Correctness caveat (TP4 and DP2 alike):** INT4 KV with the FP8 indexer cache corrupts some requests in mixed-length
prefill steps. Until it's fixed, serve INT4 KV with the BF16 indexer cache.

Results, recipe and caveats:
[docs/experiments/flash_next_dp2_tp2_20261020.md](../docs/experiments/flash_next_dp2_tp2_20261020.md).

This directory is a snapshot of Son's vLLM Flash-Next tree, re-synced on 21 Oct to `fnx` 75148ab (fnx_int3 and fnx_dp2 at 8a38780); the earlier
measured runs used older commits of the same tree. On 24 Oct the Kaggle bundle sources (`jobs/fnx_s48_kaggle/` and
the plugins the bundle ships, expert skipping included) were synced to `fnx` 2052877, byte for byte what the s56h
bundle shipped. Two exceptions: `jobs/fnx_boot/fnx_boot.py` keeps Jack's humming cache dir and pip install, and
`jobs/fnx_kaggle_load/make_kaggle_load.py` keeps Jack's `--slug`. Both only add to the fnx versions the bundle
shipped. The ARC-3 transfer notes are left out. The paths mirror that tree, so the scripts run from here unchanged. Start with
[../FLASHNEXT-START-HERE.md](../FLASHNEXT-START-HERE.md).

| Path | What |
|---|---|
| `jobs/fnx_kaggle_load/` | The fast-load recipe: its README, the Kaggle notebook builders, the `fnx_overlay` loader plugin (`plugin/arc2_fnx_load`), the overlay builder and the lossless check |
| `fnx/plugins/` | The env-gated vLLM 0.30 plugins of the INT4 stack: INT4 QSA KV, quantized HC up-projections, load diagnostics, ... |
| `jobs/fnx_boot/fnx_boot.py`, `jobs/fnx_lanes/fnx_lanes.py`, `jobs/fnx_bootlab/fnx_bootlab.py` | The serving argv (`fnx_server_argv`), the "full" config, the log-phase parser |
| `arc2vllm/` | The expert pruner, dense INT4 requantizer, safetensors byte tools, and load / metrics helpers |
| `masks/keep384_jack.json` | Your prune25 mask, in the pruner's `arc2-keep-v1` format |
| `jobs/fnx_dp2/`, `fnx/plugins/arc2_fnx_plugins/dp_tp_moe.py` | DP2 x TP2 + EP4 serving (the plugin, the box job, the summary tool) |
| `masks/cap/keep340_tau.json`, `masks/keep384_speedonly.json` | The keep-340 uneven mask and the speed-only 384 mask the DP2 numbers used |
| `arc2vllm/requant_experts.py`, `jobs/fnx_int3/` | INT3 (g128) expert overlay for stock vLLM 0.30 (humming serves 3-bit layers, no plugin) and its int4-vs-int3 box job |
| `jobs/fnx_speed/` | Per-knob speed lab at the 64k cap (MTP sweep arms, DP2 arms) |
| `jobs/fnx_quality/` | Teacher-forced KL, batch-invariance and corruption-probe modes; `probe_report.py`, `kl_report.py` |
| `fnx/plugins/arc2_fnx_plugins/{owner_check,layer_dump}.py` | Debug plugins used to hunt the INT4-KV x FP8-indexer corruption (env-gated, off by default) |
| `jobs/fnx_s48_kaggle/` | The Kaggle 4x L4 entry bundles: `make_s48_kaggle.py --stack s48/s56/s56k/s56h` with one config per stack (s56k is the 41.81 entry; s56h adds the hadacore row pad), the cache and overlay-build notebooks, `kaggle_fast.py` and the loader plugin. The builder reads the ARC-AGI-2 training data from `D:\codex-work\arc2026\data`: edit `FILES` for another machine |
| `fnx/plugins/arc2_fnx_plugins/{p2p_comm,kv_block,indexer_shard,hada_pad,logits_topk,w8a16,skip_experts,pause_in_place}.py` | The bundle's plugins, each off unless its env is set: P2P collectives for the TP2 pairs (`ARC2_FNX_P2P`), KV block size (`ARC2_FNX_KV_BLOCK`), the indexer cache sharded across the TP pair, the hadacore row pad (`ARC2_FNX_HADA_PAD`, works around vllm-project/vllm#63514), top-K logits gather, the INT8 dense GEMM backend, batch-aware expert skipping, pause in place on KV overflow |

The serving config is "full":
- INT4 GDN / QSA / HC-up (`requant_dense --clip`);
- `--kv-cache-dtype int4_per_token_head` and `--attention-config '{"indexer_kv_dtype":"fp8"}'`. For real serving
  (many requests at once), drop the attention-config to get the BF16 indexer: INT4 KV + FP8 indexer corrupts some
  concurrent requests (see ../FLASHNEXT-START-HERE.md);
- `ARC2_FNX_QSA_FP8KV=1` and `ARC2_FNX_QUANT_HC=1`;
- TP4 + EP4, Marlin MoE, host-pinned FP8 PLE, util 0.96, CUDA graphs 1-64.

Build and run (Windows needs absolute `-p` paths for the Kaggle CLI; see `jobs/fnx_kaggle_load/README.md`):
```
python jobs/fnx_kaggle_load/make_kaggle_load.py bundle --owner <you>
python -m kaggle datasets create -p <abs>/jobs/fnx_kaggle_load/_kaggle/bundle
python jobs/fnx_kaggle_load/make_kaggle_load.py venv --owner <you>
python -m kaggle kernels push -p <abs>/jobs/fnx_kaggle_load/_kaggle/venv
```
Then do the same for `build`, `cold` and `warm`, in that order. Each step uses the previous step's output.

The Kaggle pieces Son built are **private to `sonphamorg`**: the `arc2fnx-load-bundle` dataset and the notebooks
`arc2fnx-venv-vllm030`, `arc2fnx-k384-overlay-build`, `arc2fnx-k384-coldboot` and `arc2fnx-k384-fastload`. A
submission from another account needs them shared, or rebuilt there with the commands above.
