"""Flash-Next stack r64v2 (Son, 31-Oct: "give them what they need": Lattice's entry on the v2 stack): stack r64 (below)
plus the KV / speed levers of the eval60 arm that scored 50.0 at 884.5 tok/s with 0 preemptions
(arc2fnx-e60h-v2od-1029; its summary.json argv and extra_env, lever for lever):
  FP8 indexer keys + KV block 1280   --attention-config indexer_kv_dtype fp8; ARC2_FNX_KV_BLOCK=1280
  ARC2_FNX_COMPACT_REJECT=1          MTP verification on the top-64 candidates (compact_reject.py)
  ARC2_FNX_GDN_REPLAY=8              GDN state written once per 8 buffered MTP tokens (gdn_replay.py)
  ARC2_FNX_GDN_SPEC_PRIVATE=1        the MTP column of the GDN state in private compact buffers (gdn_spec_private.py)
  ARC2_FNX_STATE_SLOTS=96            PLE + indexer-ring states in private slots, not pool blocks (state_slots.py; the
                                     28-Oct V2 warm-up crash fixed by clamping warm-up ids, box arc2fnx-slotsfix2-1029)
  KV pool 2,168,470 tokens per engine (22.06x at 98k, +16.8% vs r64), util 0.96, 64 lanes.
Knobs read from the process env when the runtime imports this file (set them in a cell before the runtime starts):
  FNX_STACK_UTIL=0.95                gpu-memory-utilization (keep192 masks: 0.95, after a w8a16 kernel-load OOM at 0.96)
  FNX_STACK_SKIP=0                   no skip-4 refill (drops ARC2_FNX_SKIP_EXPERTS / _MIN_ROWS / _FUSED / _FUSED_CHECK;
                                     Jack 31-Oct: skip-4 costs keep192 5-8 of 47 holdout outputs)
  FNX_STACK_LOGIT_BIAS=248046:-3;248044:-3   server-wide stop-token bias (logits_topk.py ARC2_FNX_LOGIT_BIAS), so
                                     compact rejection stays on; a request logit_bias sends its batch to the stock path
Never run on Kaggle before 31-Oct: the visible run must serve FN. Same checkpoint as r64 (r64 overlay build and cache).

Flash-Next stack r64 (Son, 25-Oct: "package REAP-256 + MTP-1 at 64 lanes with the hadacore pad and QSA table as the
next Kaggle entry"). make_s48_kaggle.py --stack r64 ships this file into the r64 bundle as s48_config.py, the module
name the C27 runtime, the overlay build and the cache kernel import.

This is the eval120 arm int8-skip4-fuse-lmh8-hcd-embed-mix-rep-ltk-p2p-l64-mtp1 with ARC2_FNX_HADA_PAD=128 and the
QSA sparse table, copied argv for argv and env for env from that run's summary.json (arc2fnx-e120-w2b-qss-1025):
  REAP-256  keep256_reap.json: keep256_tau's per-layer counts (156-336 experts, uneven), each layer's experts re-ranked
            by REAP among keep408_tau's; INT8 dense / lm_head / HC as stack56 (requant --bits 8 --clip)
  MTP-1     the hybrid repo's own MTP drafter (runtime/mtp-int4-g32: INT4-g32 routed experts, BF16 dense, 4.16 GB)
            proposes one token per lane per step; acceptance 0.63 on eval120. Its MoE runs the Triton unquantized path
            (ARC2_FNX_UNQUANT_MOE=triton, as every MTP arm). Decode-only graphs at 2x the lane sizes (1 + 1 tokens)
  64 lanes  32 per engine; KV pool 1.86M tokens per engine (4,096-token pages of 1,248-token KV blocks)
  QSA       ARC2_FNX_QSA_SPARSE: launch configs per decode row count where qssbench found one >= 3% faster than
            stock (exact; stock elsewhere)
On top of stack56h's levers (s56h_config.py: skip-4 fused refill, host embedding, Triton W8A16 mix, top-64 logits,
P2P collectives, 2048-token chunks, KV block 1248, hadacore pad). Five same-config eval120 boxes (24-25 Oct, 90-min
window, Jack's plain client at a 65,536 cap): 1,009-1,064 tok/s steady, 28-35 solved, 18.7-23.3 solved/h, vs
stack56h's 945 tok/s / 22 / 14.7 on the same panel.
Added for the entry, as on stack56: --reasoning-config with the end phrase the client's adaptive cap relies on
(thinking_token_budget forces the answer before the context limit). The eval boxes above ran without it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

MASK = "keep256_reap.json"
REQUANT_MODULES = "gdn,qsa,hc_up,lm_head,hc_down"
# the overlay build's work dirs and overlay name (box_overlay_s48.py; stack48's are k340tau / k340tau_q8lmhcd)
PRUNED, QUANT, OVERLAY_NAME = "r256reap", "r256reap_q8lmhcd", "r256reap-q8lmhcd"
LANES, DP, TP = 64, 2, 2
BATCH, MAX_LEN = 2048, 98304
UTIL = float(os.environ.get("FNX_STACK_UTIL", "0.96"))
KV = "int4_per_token_head"
MTP = 1  # draft tokens per lane per step
GRAPH_SIZES = [8, 16, 32, 48, 64]  # per engine, FULL_DECODE_ONLY: (1 + MTP) x [4, 8, 16, 24, 32], as the measured run
CUDAGRAPH_MODE = "FULL_DECODE_ONLY"
CLIENT_CONCURRENCY = LANES + 1
THINK_END = "\n\nI must stop thinking now and give my final answer.\n</think>"
REASONING_CONFIG = {"reasoning_parser": "qwen3", "reasoning_start_str": "<think>", "reasoning_end_str": THINK_END}
# The client's scheduler (C27 cfg keys), as stack56h. 24 long lanes at ~85k plus 40 others at ~35k fill ~93% of the
# 3.71M-token pool over both engines (stack56h: 24 + 32 in 3.52M).
SCHEDULER = {"direct_tail_pass": True, "direct_tail_resume": True, "direct_tail_priority": "finish",
             "direct_adaptive_cap": 65536, "direct_long_lanes": 24, "direct_tail_max_tries": 3,
             "direct_tail_force_tokens": 2048, "direct_tail_resume_total": MAX_LEN}
DRAFT = "mtp-int4-g32"
QSA_SPARSE = "4:64,2,33,1;8:128,4,17,2;16:128,4,17,2;24:16,1,16,2;28:16,1,16,2;56:16,1,8,1"


def draft_dir() -> Path:
    """The MTP drafter: $FNX_MTP_DRAFT, else a Kaggle input holding mtp-int4-g32/ (the arc2fnx-mtp-drafter notebook's
    output), else the box download under the hybrid (fnx_boot with FNX_DL_MTP=1). Missing is an error: this stack's
    graph sizes and lane count assume the drafter."""
    cands = [Path(os.environ["FNX_MTP_DRAFT"])] if os.environ.get("FNX_MTP_DRAFT") else []
    root = Path("/kaggle/input")
    if root.is_dir():
        for depth in range(1, 5):
            cands += sorted(root.glob("/".join(["*"] * depth) + "/" + DRAFT))
    cands.append(Path(os.environ.get("TMP_DIR", "/tmp/arc2")) / "models" / "hybrid" / "runtime" / DRAFT)
    for c in cands:
        if (c / "config.json").is_file() and (c / "mtp-dense.safetensors").is_file():
            return c
    raise FileNotFoundError(f"no MTP drafter {DRAFT}/ (looked at {[str(c) for c in cands][:6]})")


def server_argv(py, model_dir, port: int = 8043, overlay: bool = True) -> list[str]:
    spec = {"method": "mtp", "num_speculative_tokens": MTP, "model": str(draft_dir())}
    argv = [py, "-m", "vllm.entrypoints.openai.api_server", "--model", model_dir, "--tokenizer", model_dir,
            "--served-model-name", "fnx", "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
            "--tensor-parallel-size", TP, "--data-parallel-size", DP, "--enable-expert-parallel",
            "--distributed-executor-backend", "mp", "--language-model-only", "--max-model-len", MAX_LEN,
            "--max-num-seqs", LANES // DP, "--max-num-batched-tokens", BATCH, "--gpu-memory-utilization", UTIL,
            "--kv-cache-dtype", KV, "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin",
            "--reasoning-parser", "qwen3", "--reasoning-config", json.dumps(REASONING_CONFIG),
            "--enable-chunked-prefill", "--no-enable-prefix-caching", "--cpu-offload-gb", 0,
            "--compilation-config", json.dumps({"cudagraph_capture_sizes": GRAPH_SIZES, "cudagraph_mode": CUDAGRAPH_MODE}),
            "--engram-config", json.dumps({"cpu_offload": True}),
            "--attention-config", json.dumps({"indexer_kv_dtype": "fp8"}),
            "--speculative-config", json.dumps(spec)]
    if overlay:
        argv += ["--load-format", "fnx_overlay"]
    return [str(x) for x in argv]


# Kaggle 4x L4 host-memory layout, as in s48_config.py (v6: one PLE copy sharded over all four ranks, pinned at its
# exact size; 4.4-min boot)
KAGGLE_ENGRAM = {"cpu_offload": True, "embedding_across_dp": True}
KAGGLE_LOAD_ENV = {"ARC2_FNX_PLE_REGISTER": "1"}


def server_env(bundle: Path) -> dict[str, str]:
    """The measured run's server env (its extra_env, OMP_NUM_THREADS as in stack48), tile table from the bundle, with the
    FNX_STACK_SKIP / FNX_STACK_LOGIT_BIAS knobs applied."""
    env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", "ARC2_FNX_LOAD_DIAG": "1", "ARC2_FNX_QSA_FP8KV": "1",
            "ARC2_FNX_QUANT_HC": "1", "ARC2_FNX_DPTP_MOE": "dp", "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128",
            "ARC2_FNX_PER_LAYER_EXPERTS": "1", "ARC2_FNX_SKIP_EXPERTS": "4", "ARC2_FNX_SKIP_MIN_ROWS": "8",
            "ARC2_FNX_QUANT_HC_DOWN": "1", "ARC2_FNX_QUANT_LM_HEAD": "1", "ARC2_FNX_EMBED_HOST": "1",
            "ARC2_FNX_SKIP_FUSED": "1", "ARC2_FNX_SKIP_FUSED_CHECK": "50",
            "ARC2_FNX_LOGITS_TOPK": "64", "ARC2_FNX_LOGITS_TOPK_CHECK": "200",
            "ARC2_FNX_P2P": "ag,rs,ar", "ARC2_FNX_P2P_CHECK": "20", "ARC2_FNX_P2P_CTAS": "ag=8,rs=8,ar=16",
            "ARC2_FNX_KV_BLOCK": "1280", "ARC2_FNX_COMPACT_REJECT": "1", "ARC2_FNX_GDN_REPLAY": "8",
            "ARC2_FNX_GDN_SPEC_PRIVATE": "1", "ARC2_FNX_STATE_SLOTS": "96", "ARC2_FNX_HADA_PAD": "128",
            "ARC2_FNX_UNQUANT_MOE": "triton",
            "ARC2_FNX_QSA_SPARSE": QSA_SPARSE,
            "ARC2_FNX_W8A16": "mix", "ARC2_FNX_W8A16_CONFIG": str(Path(bundle) / "w8a16_configs.json")}
    if os.environ.get("FNX_STACK_SKIP") == "0":
        for k in ("ARC2_FNX_SKIP_EXPERTS", "ARC2_FNX_SKIP_MIN_ROWS", "ARC2_FNX_SKIP_FUSED", "ARC2_FNX_SKIP_FUSED_CHECK"):
            env.pop(k, None)
    if os.environ.get("FNX_STACK_LOGIT_BIAS"):
        env["ARC2_FNX_LOGIT_BIAS"] = os.environ["FNX_STACK_LOGIT_BIAS"]
    return env
