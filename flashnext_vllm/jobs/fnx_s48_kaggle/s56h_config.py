"""Flash-Next stack56h: stack56k (s56k_config.py, the entry that scored 41.81 public) plus the hadacore row-padding
fix for the INT4 KV write (24-Oct; vllm-project/vllm#63514). make_s48_kaggle.py --stack s56h ships this file into the s56h bundle as s48_config.py, the
module name the C27 runtime, the overlay build and the cache kernel import, so nothing else changes name.

This is the eval120-measured arm int8-skip4-fuse-lmh8-hcd-embed-mix-ltk-p2p at 56 lanes with the M1 + M2 KV levers
(e120-w56m-1023: 920 tok/s steady from minute 20 vs the same-day 48-lane control's 776, 4 preemptions, KV pool
1.66M tokens per engine vs 1.37M), copied argv for argv and env for env from that run's summary.json, on top of
stack48 (s48_config.py):
  M1  --max-num-batched-tokens 2048: a smaller activation peak, +14.6% KV pool (exact)
  M2  FULL_DECODE_ONLY CUDA graphs at 4 / 8 / 16 / 24 and the lane count per engine (28): +6.1% KV pool (exact)
  ltk each TP rank all-gathers its top-64 logits, not the full vocab (ARC2_FNX_LOGITS_TOPK; exact at the
      checkpoint's top_k 20, and the plugin refuses otherwise)
  p2p push-based P2P all-gather / reduce-scatter over the DP pair and TP all-reduce (ARC2_FNX_P2P; bit-equal to NCCL
      and the custom all-reduce in live checks)
plus --reasoning-config with the end phrase the client's adaptive cap relies on (thinking_token_budget forces the
answer before the context limit; the eval60 tailcap box ran with it).
On top of stack56 (Son's gate, 23-Oct): ARC2_FNX_KV_BLOCK=1248 (kv_block.py: smaller attention blocks, Mamba state
pages unpadded; exact). e120-w56b2-1023 against w56m: 935.8 vs 920.2 tok/s, 24 vs 24 solved on the 63 outputs both
completed, 0 vs 4 preemptions, KV pool 3.52M vs 3.32M tokens. util stays 0.96 (0.975 ran out of GPU memory loading a
Triton kernel on eval120).
On top of stack56k (24-Oct): ARC2_FNX_HADA_PAD=128 (hada_pad.py). vLLM 0.30's hadacore Hadamard in the INT4 KV write
returns garbage for 1,101 of 4,352 odd row counts and can fault on unmapped memory (the first-prefill illegal
address, 1 in 3 to 6 in 7 boots depending on setup); padded to 128 rows it is right for every N, bitwise equal
on the rows stock got right. eval120: s56k + fix 945 tok/s, 22 solved / 90 min, 0 crashes; its same-day no-fix
control crashed at the first prefill.
"""
from __future__ import annotations

import json
from pathlib import Path

MASK = "keep340_tau.json"
REQUANT_MODULES = "gdn,qsa,hc_up,lm_head,hc_down"
LANES, DP, TP = 56, 2, 2
BATCH, UTIL, MAX_LEN = 2048, 0.96, 98304
KV = "int4_per_token_head"
GRAPH_SIZES = [4, 8, 16, 24, 28]  # per engine, FULL_DECODE_ONLY: what the measured run captured for 28 lanes per engine
CUDAGRAPH_MODE = "FULL_DECODE_ONLY"
CLIENT_CONCURRENCY = LANES + 1
THINK_END = "\n\nI must stop thinking now and give my final answer.\n</think>"
REASONING_CONFIG = {"reasoning_parser": "qwen3", "reasoning_start_str": "<think>", "reasoning_end_str": THINK_END}
# The client's scheduler on this stack (C27 cfg keys; notebook_fnx_s48.py --stack s56 sets them). Long lanes: at most
# this many requests past the 65,536-token soft cap at once. 24 long lanes at ~85k plus 32 others at ~35k fill ~95%
# of the 3.32M-token pool over both engines (the cc-h2h75 box held 24 resumed lanes at 79% of a 1.37M engine pool).
SCHEDULER = {"direct_tail_pass": True, "direct_tail_resume": True, "direct_tail_priority": "finish",
             "direct_adaptive_cap": 65536, "direct_long_lanes": 24, "direct_tail_max_tries": 3,
             "direct_tail_force_tokens": 2048, "direct_tail_resume_total": MAX_LEN}


def server_argv(py, model_dir, port: int = 8043, overlay: bool = True) -> list[str]:
    argv = [py, "-m", "vllm.entrypoints.openai.api_server", "--model", model_dir, "--tokenizer", model_dir,
            "--served-model-name", "fnx", "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
            "--tensor-parallel-size", TP, "--data-parallel-size", DP, "--enable-expert-parallel",
            "--distributed-executor-backend", "mp", "--language-model-only", "--max-model-len", MAX_LEN,
            "--max-num-seqs", LANES // DP, "--max-num-batched-tokens", BATCH, "--gpu-memory-utilization", UTIL,
            "--kv-cache-dtype", KV, "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin",
            "--reasoning-parser", "qwen3", "--reasoning-config", json.dumps(REASONING_CONFIG),
            "--enable-chunked-prefill", "--no-enable-prefix-caching", "--cpu-offload-gb", 0,
            "--compilation-config", json.dumps({"cudagraph_capture_sizes": GRAPH_SIZES, "cudagraph_mode": CUDAGRAPH_MODE}),
            "--engram-config", json.dumps({"cpu_offload": True})]
    if overlay:
        argv += ["--load-format", "fnx_overlay"]
    return [str(x) for x in argv]


# Kaggle 4x L4 host-memory layout, as in s48_config.py (v6: one PLE copy sharded over all four ranks, pinned at its
# exact size; 4.4-min boot)
KAGGLE_ENGRAM = {"cpu_offload": True, "embedding_across_dp": True}
KAGGLE_LOAD_ENV = {"ARC2_FNX_PLE_REGISTER": "1"}


def server_env(bundle: Path) -> dict[str, str]:
    """The measured run's server env (its extra_env, OMP_NUM_THREADS as in stack48), tile table from the bundle."""
    return {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", "ARC2_FNX_LOAD_DIAG": "1", "ARC2_FNX_QSA_FP8KV": "1",
            "ARC2_FNX_QUANT_HC": "1", "ARC2_FNX_DPTP_MOE": "dp", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128",
            "ARC2_FNX_PER_LAYER_EXPERTS": "1", "ARC2_FNX_SKIP_EXPERTS": "4", "ARC2_FNX_SKIP_MIN_ROWS": "8",
            "ARC2_FNX_QUANT_HC_DOWN": "1", "ARC2_FNX_QUANT_LM_HEAD": "1", "ARC2_FNX_EMBED_HOST": "1",
            "ARC2_FNX_SKIP_FUSED": "1", "ARC2_FNX_SKIP_FUSED_CHECK": "50",
            "ARC2_FNX_LOGITS_TOPK": "64", "ARC2_FNX_LOGITS_TOPK_CHECK": "200",
            "ARC2_FNX_P2P": "ag,rs,ar", "ARC2_FNX_P2P_CHECK": "20", "ARC2_FNX_P2P_CTAS": "ag=8,rs=8,ar=16",
            "ARC2_FNX_KV_BLOCK": "1248", "ARC2_FNX_HADA_PAD": "128",
            "ARC2_FNX_W8A16": "mix", "ARC2_FNX_W8A16_CONFIG": str(Path(bundle) / "w8a16_configs.json")}
