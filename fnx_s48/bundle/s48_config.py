"""Flash-Next stack48: the serving config the Kaggle entry runs, in one place.

This is the eval120-measured arm int8-skip4-fuse-lmh8-hcd-embed-mix at 48 lanes (arc2fnx-e120-stack48f-1022: 774 tok/s
steady, 16.7 solved/h over a 90-minute window, client concurrency 49), copied argv for argv and env for env from that
run's summary.json. The Kaggle overlay build (box_overlay_s48.py) and the notebook runtime both import it, so the
compile caches the build packs were made by exactly the launch the notebook makes (vLLM keys them on argv and the
model path).
  checkpoint  keep340_tau (uneven, ARC2_FNX_PER_LAYER_EXPERTS) of the public W4A16 hybrid; requant_dense --bits 8
              --clip of the GDN / QSA / HC-up projections, lm_head and HC down/inject
  layout      DP2 x TP2 + EP4 (ARC2_FNX_DPTP_MOE=dp), 24 lanes per engine, 4096-token chunks, util 0.96,
              INT4 KV (per token, per head) + BF16 indexer cache, bf16 Mamba state, Marlin MoE, CUDA graphs 1..24
  plugins     skip-4 batch-aware expert refill (8-row floor) through the fused Triton refill, INT8 lm_head, INT8 HC
              down, host embedding, Triton W8A16 for the small layers (lev-d tile table), FP8 QSA main-KV plugin
              (inert with INT4 KV, as measured), PLE on the host
"""
from __future__ import annotations

import json
from pathlib import Path

MASK = "keep340_tau.json"
REQUANT_MODULES = "gdn,qsa,hc_up,lm_head,hc_down"
LANES, DP, TP = 48, 2, 2
BATCH, UTIL, MAX_LEN = 4096, 0.96, 98304
KV = "int4_per_token_head"
GRAPH_SIZES = [1, 2, 4, 8, 12, 16, 23, 24]  # per engine: what the measured run captured for 24 lanes per engine
CLIENT_CONCURRENCY = LANES + 1


def server_argv(py, model_dir, port: int = 8043, overlay: bool = True) -> list[str]:
    argv = [py, "-m", "vllm.entrypoints.openai.api_server", "--model", model_dir, "--tokenizer", model_dir,
            "--served-model-name", "fnx", "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
            "--tensor-parallel-size", TP, "--data-parallel-size", DP, "--enable-expert-parallel",
            "--distributed-executor-backend", "mp", "--language-model-only", "--max-model-len", MAX_LEN,
            "--max-num-seqs", LANES // DP, "--max-num-batched-tokens", BATCH, "--gpu-memory-utilization", UTIL,
            "--kv-cache-dtype", KV, "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin",
            "--reasoning-parser", "qwen3", "--enable-chunked-prefill", "--no-enable-prefix-caching",
            "--cpu-offload-gb", 0, "--compilation-config", json.dumps({"cudagraph_capture_sizes": GRAPH_SIZES}),
            "--engram-config", json.dumps({"cpu_offload": True})]
    if overlay:
        argv += ["--load-format", "fnx_overlay"]
    return [str(x) for x in argv]


# Kaggle 4x L4 host-memory layout, not a serving knob (22-Oct v4/v5). One PLE copy sharded over all four ranks
# (vLLM embedding_across_dp, same values) instead of a TP-sharded replica per DP engine, page-locked at its exact
# size (arc2_fnx_load ple_pin.py): 51 GB of the 185.8 GB container instead of 102 GB. Measured there: two replicas
# booted in 21 min (the page cache thrashed: weights and PLE rows re-read over gcsfuse) and served 855 tok/s; one
# shared copy booted in 6.8 min and served 817 tok/s (a longer, later window). The C27 entry and the cache kernel use
# these.
KAGGLE_ENGRAM = {"cpu_offload": True, "embedding_across_dp": True}
KAGGLE_LOAD_ENV = {"ARC2_FNX_PLE_REGISTER": "1"}


def server_env(bundle: Path) -> dict[str, str]:
    """The measured run's server env (its extra_env), with the tile table read from the bundle."""
    return {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", "ARC2_FNX_LOAD_DIAG": "1", "ARC2_FNX_QSA_FP8KV": "1",
            "ARC2_FNX_QUANT_HC": "1", "ARC2_FNX_DPTP_MOE": "dp", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128",
            "ARC2_FNX_PER_LAYER_EXPERTS": "1", "ARC2_FNX_SKIP_EXPERTS": "4", "ARC2_FNX_SKIP_MIN_ROWS": "8",
            "ARC2_FNX_QUANT_HC_DOWN": "1", "ARC2_FNX_QUANT_LM_HEAD": "1", "ARC2_FNX_EMBED_HOST": "1",
            "ARC2_FNX_SKIP_FUSED": "1", "ARC2_FNX_SKIP_FUSED_CHECK": "50", "ARC2_FNX_W8A16": "mix",
            "ARC2_FNX_W8A16_CONFIG": str(Path(bundle) / "w8a16_configs.json")}
