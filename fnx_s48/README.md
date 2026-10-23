# fnx_s48: the Flash-Next serving stack behind Son's 10-22 entry (v6)

The notebook `notebooks/arc2026-nvarc38-fnx-s48-v030-20261022.ipynb` (v6, submitted 22-Oct) runs Jack's NVARC 38.61
cells. It then serves Flash-Next "stack48" through `scripts/c27_fnx_s48_runtime.py`. Everything that runtime loads from
its Kaggle inputs is here, copied unchanged from what v6 ran (git may normalize line endings):
- the plugin code, extracted from the three wheels in the `sonphamorg/arc2fnx-s48-bundle` dataset;
- the bundle scripts from that dataset;
- the overlay-build and cache kernels.

The development tree (Son's local `arc2-vllm`, branch `fnx`) has moved on since v6. Treat this folder as the v6
snapshot, not the live code.

## The stack (`bundle/s48_config.py` has the exact argv and env)

| Part | What v6 runs |
|---|---|
| Checkpoint | keep-340 uneven expert prune (`bundle/keep340_tau.json`) of the public W4A16 hybrid. INT8 (`bundle/requant_dense.py --bits 8`) for the GDN / QSA / HC-up projections, the lm_head and HC down/inject. |
| Layout | vLLM 0.30, DP2 x TP2 + EP4 (`ARC2_FNX_DPTP_MOE=dp`), 48 lanes (24 per engine), 4,096-token chunks, util 0.96, INT4 KV + BF16 indexer cache, BF16 Mamba state, Marlin MoE, CUDA graphs 1..24 |
| Plugins (`ARC2_FNX_*`, all env-gated) | skip-4 batch-aware expert refill through a fused Triton kernel, INT8 lm_head, INT8 HC down, host embedding, Triton W8A16 for the small layers (`bundle/w8a16_configs.json` tile table), PLE on the host |
| Load | `arc2_fnx_load`: the fnx_overlay format, one shared exact-size pinned PLE copy for both engines, and per-GPU reads of only that GPU's experts. A compile-cache pack comes from the cache kernel. |

Measured:
- eval120, 90 min, client concurrency 49: 774 tok/s steady, 16.7 solved/h.
- Kaggle rehearsal: 4.4-minute boot, 870 tok/s steady, peak host RAM 172 of 185.8 GB.

## Layout

| Path | Kaggle piece | Contents |
|---|---|---|
| `plugins/arc2_fnx_plugins/` | wheel in the bundle | vLLM general plugin `arc2_fnx` (all `ARC2_FNX_*` switches) |
| `plugins/arc2_fnx_load/` | wheel in the bundle | vLLM general plugin `arc2_fnx_load` (overlay loader, PLE pinning, read plans) |
| `plugins/arc2_fnx_dptp_entry/` | wheel in the bundle | entry points only: `dp_tp_moe` and `oom_margin` registration |
| `bundle/` | dataset `sonphamorg/arc2fnx-s48-bundle` | build scripts, boot helpers, mask, tile table. Two files are left out here: the ARC-AGI-2 training challenges (already at `data/arc-agi-2_training_challenges.json`) and the wheels (built from `plugins/`). |
| `kaggle/overlay_build/` | kernel `sonphamorg/arc2fnx-s48-overlay-build` | 4x L4, offline: builds the overlay checkpoint that the entry mounts |
| `kaggle/cache/` | kernel `sonphamorg/arc2fnx-s48-cache` | packs the compile and kernel caches for the entry's launch |
| `kaggle/make_s48_kaggle.py` | (stager) | Stages the three pieces. It expects the `arc2-vllm` tree layout (`ROOT = HERE.parents[1]`), so it is kept here for reference. It won't run from this folder. |

Build a wheel: `pip wheel --no-deps -w dist plugins/arc2_fnx_plugins`. The same works for the other two.
