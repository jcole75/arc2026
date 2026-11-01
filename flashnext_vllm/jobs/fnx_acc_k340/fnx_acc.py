#!/usr/bin/env python3
"""Flash-Next ARC accuracy on one 4x L4 box: our fastest serving config, Jack's client, full traces.

Why: Jack's fnxacc-001 (21-Oct) ran our INT4 stack (keep-384, TP4) at 538 tok/s and got 27 of 30 requests at the 65k
cap, 1 parsed, 0 solved, where the GH200 Flash-Next stacks solve 16-18 of the same 30. This box reruns that test on the
config FLASHNEXT-START-HERE publishes (keep-340 DP2; Jack's own fnx_acc job is keep-384 only), on Jack's panel, and
keeps every trace so we can read where the reasoning goes wrong.

Arms (FNX_ACC_ARMS, in order, default "int4"): the dense precision, then optional modifiers joined by "-":
  int4  keep-340 uneven (keep340_tau.json), INT4 dense/QSA/HC-up (requant_dense --bits 4 --clip), INT4 KV + BF16
        indexer, DP2 x TP2 + EP4 (dp_tp_moe dp), util 0.96, chunk 4096 per engine: the 536.2 tok/s / 34-lane config.
        On Jack's panel: 0/30 (his keep-384 fnxacc-001).
  int8  the same with INT8 dense/QSA/HC-up: 12/30 at 448 tok/s, 12 cap-outs (21-Oct).
  -fp8kv   FP8 KV (fp8_e4m3) instead of INT4: about half INT4's pool, 16 lanes by default (FNX_ACC_LANES_FP8KV).
  -bf16kv  bf16 KV (QSA plugin off): about a quarter of the pool, 10 lanes (FNX_ACC_LANES_BF16KV); at 16 lanes Jack's
           keep-384 arm thrashed. His BF16-dense A/B: INT4 KV 6 cap-outs / 4 solved vs bf16 KV 3 / 8.
  -ssm32   --mamba-ssm-cache-dtype float32 instead of bfloat16.
  -hum     --moe-backend humming instead of marlin (vLLM 0.30 ships humming-kernels; the NVRTC builtins dir goes on
           LD_LIBRARY_PATH as for the INT3 arm). On SGLang the same kernels ran 384 tok/s vs Marlin's 177 (Jack).
  e.g. FNX_ACC_ARMS=int8-fp8kv-ssm32,int8-hum
Client: Jack's scripts/direct_arm.py, unchanged, with the flags of his fnx_acc job (flashnext_vllm/jobs/fnx_acc,
15d90aa0): xhigh, --max-tokens 65536, --attempts 1, --chain-tests, --context-tokens 81920, --seed-base 20261021,
--save-traces, --resume.
Panel (FNX_ACC_PANEL): targets30 (default) = his targets30.json, the 30 smallest eval120 outputs behind the 0/30
(GH200 references 16-18/30); holdout30 = every output of data/arc2_holdout30_task_ids.json (30 tasks, 50 outputs);
eval120 = every output of the 120 public eval tasks (172), in the client's own order (smallest tasks first).
No solutions go to the box; score_acc.py scores the download.
Timed runs (Son, 22-Oct: every speed and accuracy test keeps the lanes full): FNX_ACC_WINDOW_MINUTES=N stops the
client at N minutes from its start (it stops launching then, and the process is killed there, which aborts what is
in flight), and the client keeps lanes + 1 chains in flight, so a finished puzzle's lane refills at once and 172
outputs never drain inside the window. summary.json then has the steady window (minute 20 to the end: the first
minutes run short contexts and read high) next to the whole run; solved per hour comes from the outputs completed
inside the window, scored at home.
Env: FNX_ACC_ARMS, FNX_ACC_PANEL, FNX_ACC_MINUTES (stop launching new requests after this, per arm; 120),
FNX_ACC_WINDOW_MINUTES (0: off), FNX_ACC_LANES (box total max-num-seqs, 34), FNX_ACC_CONCURRENCY (client chains in
flight; 30, or lanes + 1 in a timed window),
FNX_ACC_THINK_BUDGET (0: off; N: budget forcing, vLLM's thinking_token_budget via the client's --thinking-budget,
with --reasoning-config on the server: at N reasoning tokens the server forces </think> and the answer follows in the
same request, so a trace that would hit the cap still answers and nothing is re-read).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

os.environ.setdefault("FNX_DP2_INDEXER", "bf16")  # INT4 KV + the FP8 indexer corrupts mixed-length prefills
import fnx_dp2 as dp  # noqa: E402  (also routes fb.fnx_server_argv through fnx_dp2's single --engram-config)

fb = dp.fb
ARMS = [a for a in os.environ.get("FNX_ACC_ARMS", "int4").split(",") if a]
MINUTES = float(os.environ.get("FNX_ACC_MINUTES", "120"))
LANES = int(os.environ.get("FNX_ACC_LANES", "34"))
WINDOW = float(os.environ.get("FNX_ACC_WINDOW_MINUTES", "0"))
CONCURRENCY = os.environ.get("FNX_ACC_CONCURRENCY")  # None: 30, or lanes + 1 in a timed window
# KV capacity levers (23-Oct, phaseb-1023, exact): FNX_ACC_BATCHED=2048 halves the per-engine prefill chunk (activation
# peak) for +14.6% KV pool; FNX_ACC_DECODE_GRAPHS=1 captures only decode graphs (FULL_DECODE_ONLY) at 4/8/16/24 and the
# lane count for +6.1%. Both measured within noise of the base decode speed at 48 lanes; prefill cost shows on eval120.
BATCHED = int(os.environ.get("FNX_ACC_BATCHED", "0"))
DECODE_GRAPHS = os.environ.get("FNX_ACC_DECODE_GRAPHS") == "1"
# FNX_ACC_KV_BLOCK=<tokens>: ARC2_FNX_KV_BLOCK (attention block size, Mamba state pages unpadded; fewer bytes of state
# blocks per lane, exact); FNX_ACC_UTIL: --gpu-memory-utilization instead of fnx_dp2's 0.96 (M4: 0.975)
KV_BLOCK = os.environ.get("FNX_ACC_KV_BLOCK", "")
UTIL = float(os.environ.get("FNX_ACC_UTIL", "0")) or None
# FNX_ACC_PREEMPT_LOG=1: one line per scheduler preemption in <arm>/preempt.jsonl (ARC2_FNX_PREEMPT_LOG; request id,
# prompt and computed tokens), so preempted outputs can be matched to their results by prompt length
PREEMPT_LOG = os.environ.get("FNX_ACC_PREEMPT_LOG") == "1"
# FNX_ACC_INDEXER_SHARD=1: ARC2_FNX_INDEXER_SHARD (QSA indexer keys sharded by token over the TP pair, exact
# selection; needs an even number of compressed states per block, e.g. FNX_ACC_KV_BLOCK=1408)
INDEXER_SHARD = os.environ.get("FNX_ACC_INDEXER_SHARD") == "1"
# FNX_ACC_MAX_TOKENS: the client's --max-tokens (default 65536). Above that (Jack's 23-Oct 80k-cap finding: 81920),
# --context-tokens becomes the server's --max-model-len so the cap fits after the prompt.
MAX_TOKENS = int(os.environ.get("FNX_ACC_MAX_TOKENS", "65536"))
# FNX_ACC_RWTEST=<traces json in the bundle>: after the smoke, run rolling_window_test.py (Son, 24-Oct: capped traces
# continued from a compressed vs full context) instead of the eval client; FNX_ACC_RWTEST_ARGS adds its flags
RWTEST = os.environ.get("FNX_ACC_RWTEST", "")
RWTEST_ARGS = os.environ.get("FNX_ACC_RWTEST_ARGS", "").split()
# FNX_ACC_RWTEST_MINUTES=N: stop the test after N minutes (a smoke; finished records stay in rwtest.jsonl)
RWTEST_MINUTES = float(os.environ.get("FNX_ACC_RWTEST_MINUTES", "0"))
# FNX_ACC_RWTEST_SCRIPT: another bundled script with the same arguments (BASE TRACES OUT + FNX_ACC_RWTEST_ARGS), e.g.
# batch_check.py (28-Oct: batch consistency of the KV-pool levers); its OUT file is still rwtest.jsonl
RWTEST_SCRIPT = os.environ.get("FNX_ACC_RWTEST_SCRIPT", "rolling_window_test.py")
# FNX_ACC_PRE_SCRIPT: a bundled script run with the venv python before each arm's server starts (GPU benches
# that need the whole GPU, e.g. uva_gather_bench.py); argv[1] = <arm dir>/pre_script.json
PRE_SCRIPT = os.environ.get("FNX_ACC_PRE_SCRIPT", "")
# FNX_ACC_KPROF="lanes:depth:gen:iters[;...]" (Son, 28-Oct: per-kernel-family profile of the r64 decode step before porting
# kernels): instead of the eval client, `lanes` synthetic streams of ~depth prompt tokens (depth_load over the bundled
# eval challenges, text only, never scored) generating `gen` tokens with ignore_eos; once all are resident and only
# decode runs, a 60 s tok/s window, then vLLM's torch profiler for `iters` engine steps on every rank -> prof_k8.py.
# Each ;-separated point restarts the server (one profile per server); `iters` comes from the first point.
# The pool sets the depth: at block 1248, 64 lanes get ~49,920 tokens each (fnx-topup, 28-Oct).
KPROF = os.environ.get("FNX_ACC_KPROF", "")
# FNX_ACC_GPUS=1 (Son, 28-Oct: "harness iteration ... faster" on RTX PRO 6000 boxes, --machine rtx6000x1): one engine at
# TP1 with every lane (no DP / EP), CUDA graphs to 2x the lanes, and the 4x L4-only plugins off (P2P collectives, the
# DP x TP MoE patch, the L4-tuned W8A16 tile table, the L4 QSA launch table). Same checkpoint, client and plugins
# otherwise. Speed differs from 4x L4, so a timed run should scale its window (FNX_ACC_WINDOW_MINUTES) and the
# client's per-lane rate (--tail-tokens-per-second in FNX_ACC_CLIENT_EXTRA) by the measured speed ratio.
GPUS = int(os.environ.get("FNX_ACC_GPUS", "4"))
L4_ONLY_ENV = ("ARC2_FNX_P2P", "ARC2_FNX_P2P_CHECK", "ARC2_FNX_P2P_CTAS", "ARC2_FNX_DPTP_MOE", "ARC2_FNX_W8A16",
               "ARC2_FNX_W8A16_CONFIG", "ARC2_FNX_QSA_SPARSE", "ARC2_FNX_FORCE_CAR", "ARC2_FNX_INDEXER_SHARD")


def single_gpu(argv: list, server_env: dict, lanes: int, spec_mult: int) -> list:
    """FNX_ACC_GPUS=1: the 4x L4 argv as one TP1 engine holding every lane."""
    argv = [str(x) for x in argv]
    i = argv.index("--tensor-parallel-size")
    argv[i + 1] = "1"
    if "--data-parallel-size" in argv:
        j = argv.index("--data-parallel-size")
        del argv[j:j + 2]
    if "--enable-expert-parallel" in argv:
        argv.remove("--enable-expert-parallel")
    argv[argv.index("--max-num-seqs") + 1] = str(lanes)
    for k, x in enumerate(argv):
        if x == "--compilation-config" and "cudagraph_capture_sizes" in argv[k + 1]:
            cc = json.loads(argv[k + 1])
            cc["cudagraph_capture_sizes"] = sorted({g for g in (8, 16, 32, 48, 64, 96, 128) if g <= lanes * spec_mult})
            argv[k + 1] = json.dumps(cc)
    for key in L4_ONLY_ENV:
        server_env.pop(key, None)
    return argv
# -roll arms (Son, 28-Oct): the server rolls a request at the context window and keeps going (ARC2_FNX_ROLL=keep,head
# [,roll_at], kv_roll.py; roll.jsonl logs it). FNX_ACC_ROLL overrides the default 40960,8192. -rollr: the same plus
# the refresh (Son: "prefill the last 2k tokens"), FNX_ACC_ROLL_REFRESH tokens (2048) re-read at each roll.
ROLL = os.environ.get("FNX_ACC_ROLL", "40960,8192")
ROLL_REFRESH = int(os.environ.get("FNX_ACC_ROLL_REFRESH", "2048"))
# -slots arms (Son, 28-Oct): PLE + indexer-ring states in private slots, not pool blocks (ARC2_FNX_STATE_SLOTS,
# state_slots.py; FNX_ACC_STATE_SLOTS request slots per engine, default 96 = 3 x 32 lanes)
STATE_SLOTS = os.environ.get("FNX_ACC_STATE_SLOTS", "96")
STEADY_FROM = 1200  # seconds after the client starts
PANEL = os.environ.get("FNX_ACC_PANEL", "targets30")
THINK = int(os.environ.get("FNX_ACC_THINK_BUDGET", "0"))
# what the server forces at the budget; a bare </think> was ignored by 4 of 12 forced traces (they kept reasoning
# in the content), so the answer can be cued with a phrase BEFORE the marker, e.g.
# FNX_ACC_THINK_END='\n\nI must stop thinking now and give my final answer.\n</think>' (a literal \n becomes a newline).
# vLLM 0.30 stops forcing once the parser's </think> appears, so text after the marker is never forced.
THINK_END = os.environ.get("FNX_ACC_THINK_END", "</think>").replace("\\n", "\n")
REASONING_ON = ["--reasoning-config", json.dumps({"reasoning_parser": "qwen3", "reasoning_start_str": "<think>",
                                                  "reasoning_end_str": THINK_END})]
REASONING = REASONING_ON if THINK or os.environ.get("FNX_ACC_REASONING_CONFIG") == "1" else []  # =1: config only
MAX_LEN = 98304  # server; the client keeps Jack's 81920 context budget
# FNX_ACC_ENTRY=1 (Son, 22-Oct: test like the hidden run): the C26/C27 entry's client flags instead of the panel ones:
# --second-guess (16,384), --context-tokens = the server's MAX_LEN, and in a timed window the entry's clocks (launches
# stop 1,500 s before the end, requests 60 s). FNX_ACC_CLIENT_EXTRA: more client flags (space-separated).
ENTRY = os.environ.get("FNX_ACC_ENTRY") == "1"
CLIENT_EXTRA = os.environ.get("FNX_ACC_CLIENT_EXTRA", "").split()
# -rep arms: a MoE-repaired checkpoint (jobs/fnx_repair): the hybrid pruned with this bundled mask (512 expert ids),
# then the bundled repair patch (router rows + shared experts, BF16) written into it, then the usual dense requant
REPAIR_MASK = os.environ.get("FNX_ACC_REPAIR_MASK")
REPAIR_PATCH = os.environ.get("FNX_ACC_REPAIR_PATCH")
# -rep with an RL adapter (Son, 30-Oct: Jack's keep192 RL checkpoint, jcole75/arc2fnx-k192-rl-overlay): this bundled
# dir holds the dataset's adapter.json / adapter.safetensors / merge_lora_overlay.py / apply_dense_overlay.py; its
# LoRA is merged into the pruned attention weights after the prune and before the dense requant (the dataset README's
# order; requanting first would silently serve the base weights)
RL_OVERLAY = os.environ.get("FNX_ACC_RL_OVERLAY")
RL_TENSORS = 156  # the README's receipt count: 36 GDN x 3 + 12 attention x 4
# int8 arms with a prebuilt RL checkpoint (Son, 1-Nov: Jack's keep256 RL step 24, whose adapter we cannot read): a
# safetensors of FINAL tensors (jcole75/arc2fnx-k256rl-overlay-build's overlay: the same keep256_reap prune, the step-24
# merge with its 156-tensor receipt, the same q8lmhcd requant), written over the arm's requanted checkpoint by
# apply_dense_overlay.py (every tensor must replace one of the same name, dtype and shape). _TENSORS: the count to require.
FINAL_OVERLAY = os.environ.get("FNX_ACC_FINAL_OVERLAY")
FINAL_TENSORS = int(os.environ.get("FNX_ACC_FINAL_OVERLAY_TENSORS", "0") or 0)
# FNX_ACC_GEN_OVERRIDE: JSON for vLLM's --override-generation-config over the checkpoint's {temperature 1.0, top_k 20,
# top_p 0.95} (30-Oct entry settings: {"top_p": 1.0}); top_k must stay 20 for -ltk's top-64 logits to be exact
GEN_OVERRIDE = os.environ.get("FNX_ACC_GEN_OVERRIDE")
# FNX_ACC_SECOND_GUESS=0: the entry client without its follow-up second guess, so slot 2 comes from the tail pass's
# fresh reruns (31-Oct: on the v2 eval60 run the follow-ups re-read 3.69M of 5.70M prefill tokens for 2 new outputs)
SECOND_GUESS = os.environ.get("FNX_ACC_SECOND_GUESS", "1") != "0"
KV_DTYPE = {"int4kv": dp.KV, "fp8kv": "fp8_e4m3", "bf16kv": "auto"}
KV_LANES = {"int4kv": LANES, "fp8kv": 16, "bf16kv": 10}   # box total; the pool shrinks ~2x (FP8) / ~4x (bf16)


def arm_spec(name: str) -> dict:
    """'int8-fp8kv-ssm32' -> dense bits, KV kind, lanes, float32 Mamba state?, humming MoE?
    -skipN: batch-aware expert refill keeping each token's own top-N (ARC2_FNX_SKIP_EXPERTS; floor 8 rows, our engines
    decode 17); -skipNkT also stops the refill at T of the 10 slots (ARC2_FNX_SKIP_TOPK); -hcd: HC down/inject in INT8 too (requant --modules ...,hc_down, ARC2_FNX_QUANT_HC_DOWN; vLLM's
    default kernel order); -lmh8: lm_head in INT8 (requant --modules ...,lm_head, ARC2_FNX_QUANT_LM_HEAD). All three
    lossy, gated on this panel (Son, 22-Oct). -d4: GDN and QSA projections in INT4 inside an int8 arm (requant
    --module-bits gdn=4,qsa=4; HC and lm_head keep their INT8; lossy, Son 25-Oct wave 1 toward 1,350 tok/s). -embed: input embedding in pinned host memory (ARC2_FNX_EMBED_HOST;
    +12.5% KV pool in lev-a, same numbers). -mix: our Triton W8A16 for the INT8 layers with K or N <= 512 (HC up,
    HC down), Marlin for the rest (ARC2_FNX_W8A16=mix with the bundled k8bench tile table; same int8 values and
    scales as Marlin). -rep: the MoE-repaired checkpoint of FNX_ACC_REPAIR_MASK + FNX_ACC_REPAIR_PATCH instead of
    keep-340 (int8 only; the plain int8 arm is its control). Lossless: -fuse runs the -skipN refill in two Triton
    kernels (ARC2_FNX_SKIP_FUSED; same rule up to ties, +5.9% in lev-f) and -ltk all-gathers each TP rank's top-64
    logits instead of the full vocab (ARC2_FNX_LOGITS_TOPK=64; exact at the checkpoint's top_k 20, refused otherwise).
    -p2p: push-based P2P all-gather / reduce-scatter over the DP pair and TP all-reduce (ARC2_FNX_P2P, p2p_comm.py;
    bit-equal to NCCL / the custom AR, +6.7% decode and +3.1% KV pool in comp-1023c; FNX_ACC_P2P_CTAS); -gate adds
    ARC2_FNX_P2P_GATE=rs (the post-MoE all-reduce pushes only once its TP peer has arrived; 1-Nov). -pl: per-layer
    load-balanced EP expert placement (ARC2_FNX_EXPERT_PLACEMENT, the bundled placement_keep340_tau.json; keep340_tau
    only, so not with -rep; rounding-level: only which GPU computes which expert changes).
    -pause: a lane that cannot get KV blocks pauses in place instead of being preempted, and nothing new is admitted
    while one is paused (ARC2_FNX_PAUSE_IN_PLACE, Son 22-Oct; pause.jsonl logs it). check_pause_in_place.py runs vLLM's
    real scheduler on CPU first and the arm is skipped if it fails. -pausem: the same, but admission goes on while lanes
    are paused if free blocks cover the margin plus one block per paused lane (ARC2_FNX_PAUSE_ADMIT=margin)."""
    head, *mods = name.split("-")
    # -skipN, or -skipNkT: the refill stops at T of the 10 slots (ARC2_FNX_SKIP_TOPK; Son, 22-Oct: skip-4 capped at 8)
    sk = next(filter(None, (re.fullmatch(r"skip(\d+)(?:k(\d+))?", m) for m in mods)), None)
    skip, skip_topk = (int(sk[1]), int(sk[2]) if sk[2] else 0) if sk else (0, 0)
    # per-arm serving size (Son, 23-Oct: REAP-256 at 64 lanes and a 131,072 context vs stack48 on one box): -lN box
    # lanes, -ctxN the server's --max-model-len (and the entry client's context); -acap the client's --adaptive-cap
    # 65536 with the server's --reasoning-config (jobs/fnx_tail_ab/direct_arm.py)
    ln = next(filter(None, (re.fullmatch(r"l(\d+)", m) for m in mods)), None)
    cx = next(filter(None, (re.fullmatch(r"ctx(\d+)", m) for m in mods)), None)
    # -mtpN: the repo's MTP drafter proposes N tokens per lane per step (submit with FNX_DL_MTP=1)
    mt = next(filter(None, (re.fullmatch(r"mtp([1-3])", m) for m in mods)), None)
    bad = set(mods) - {"fp8kv", "bf16kv", "ssm32", "hum", "hcd", "lmh8", "d4", "embed", "mix", "rep", "fuse", "ltk", "pause", "pausem",
                       "roll", "rollr", "slots", "p2p", "gate", "pl", "acap", sk[0] if sk else "", ln[0] if ln else "", cx[0] if cx else "",
                       mt[0] if mt else ""}
    if skip_topk and skip_topk < skip:
        raise ValueError(f"arm {name!r}: the cap {skip_topk} is below the {skip} own experts")
    if "fuse" in mods and not skip:
        raise ValueError(f"arm {name!r}: -fuse needs -skipN")
    if "pl" in mods and "rep" in mods:
        raise ValueError(f"arm {name!r}: -pl's placement table is for keep340_tau's experts, not the -rep mask")
    if "d4" in mods and head != "int8":
        raise ValueError(f"arm {name!r}: -d4 is INT4 GDN/QSA inside an int8 arm (int4 already has them at 4 bits)")
    if "rep" in mods and (head != "int8" or not REPAIR_MASK):  # the patch is optional: a mask-only re-rank
        raise ValueError(f"arm {name!r}: -rep needs int8 and FNX_ACC_REPAIR_MASK (+ FNX_ACC_REPAIR_PATCH if repaired)")
    if head not in ("int4", "int8") or bad or {"fp8kv", "bf16kv"} <= set(mods):
        raise ValueError(f"arm {name!r}: int4|int8, then any of -fp8kv|-bf16kv, -ssm32, -hum, -skipN, -hcd, -lmh8, "
                         "-embed, -mix, -rep, -fuse, -ltk, -p2p, -pl, -pause, -pausem")
    kv = "bf16kv" if "bf16kv" in mods else "fp8kv" if "fp8kv" in mods else "int4kv"
    lanes = int(ln[1]) if ln else int(os.environ.get(f"FNX_ACC_LANES_{kv.upper()}", KV_LANES[kv]))
    return {"bits": int(head[3:]), "kv": kv, "lanes": lanes, "ssm32": "ssm32" in mods, "hum": "hum" in mods,
            "max_len": int(cx[1]) if cx else MAX_LEN, "acap": "acap" in mods, "mtp": int(mt[1]) if mt else 0,
            "skip": skip, "skip_topk": skip_topk, "hcd": "hcd" in mods, "lmh8": "lmh8" in mods, "d4": "d4" in mods,
            "embed": "embed" in mods,
            "mix": "mix" in mods,
            "rep": "rep" in mods, "fuse": "fuse" in mods, "ltk": "ltk" in mods, "p2p": "p2p" in mods, "pl": "pl" in mods,
            "gate": "gate" in mods,
            "pause": bool({"pause", "pausem"} & set(mods)), "pause_admit": "margin" if "pausem" in mods else "strict",
            "roll": bool({"roll", "rollr"} & set(mods)), "roll_refresh": ROLL_REFRESH if "rollr" in mods else 0,
            "slots": "slots" in mods}


def pause_stats(path) -> dict:
    """Totals of the pause_in_place log over both engines: pauses, resumes, guard fallbacks, paused lane minutes."""
    try:
        ev = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return {}
    last = {}
    for e in ev:
        if e.get("event") == "summary":
            last[e.get("pid")] = e
    count = {k: sum(e.get("event") == k for e in ev) for k in ("pause", "resume", "gone", "fallback")}
    return {"installs": [e.get("patch") for e in ev if e.get("event") == "install"], **count,
            "paused_lane_minutes": round(sum(e.get("paused_s", 0) for e in ev if e.get("event") in ("resume", "gone"))
                                         / 60, 1),
            "held_admission_steps": sum(s.get("held_steps", 0) for s in last.values()),
            "paused_at_last_summary": sum(s.get("paused_now", 0) for s in last.values())}


def use_model(rep: bool) -> None:
    """Point fnx_dp2's prune names at keep-340 or at the repair mask (its own _rep dirs: the patch goes in in place)."""
    if not rep:
        dp.set_keep(340, "keep340_tau.json", True)
        return
    keep = json.loads((fb.JOB / REPAIR_MASK).read_text())["keep"]
    dp.set_keep(round(sum(len(v) for v in keep.values()) / len(keep)), REPAIR_MASK, True)
    dp.PRUNED, dp.QUANT = dp.PRUNED + "_rep", dp.PRUNED + "_rep_q4"


def apply_repair() -> None:
    """patch_tensors.py into the pruned dir once (after the prune, before any dense requant reads it)."""
    pruned = fb.MODELS / dp.PRUNED
    if (pruned / "PATCH_RECEIPT.json").exists():
        return
    sys.path.insert(0, str(fb.JOB))
    from safetensors_raw import read_header

    meta = read_header(fb.JOB / REPAIR_PATCH)[0].get("__metadata__") or {}
    if meta.get("mask") not in (None, REPAIR_MASK):
        raise RuntimeError(f"{REPAIR_PATCH} was trained for mask {meta.get('mask')}, not {REPAIR_MASK}")
    for q in pruned.parent.glob(dp.PRUNED + "_q8*"):  # built from the unpatched prune: stale
        shutil.rmtree(q, ignore_errors=True)
    fb.run([sys.executable, fb.JOB / "patch_tensors.py", pruned, fb.JOB / REPAIR_PATCH], log=fb.OUT / "prep" / "patch.log")
    fb.event("repair_patch", mask=REPAIR_MASK, patch=REPAIR_PATCH, pruned=dp.PRUNED)


def apply_rl_overlay() -> dict:
    """merge_lora_overlay.py from the pruned dir's own BF16 attention weights, then apply_dense_overlay.py into it, once;
    OVERLAY_RECEIPT.json must count RL_TENSORS."""
    pruned, ovl = fb.MODELS / dp.PRUNED, fb.JOB / RL_OVERLAY
    receipt = pruned / "OVERLAY_RECEIPT.json"
    if not receipt.exists():
        for q in pruned.parent.glob(dp.PRUNED + "_q8*"):  # built from the base attention weights: stale
            shutil.rmtree(q, ignore_errors=True)
        merged, log, t = fb.MODELS / "rl_merged.safetensors", fb.OUT / "prep" / "rl_overlay.log", time.time()
        fb.run([fb.PY, ovl / "merge_lora_overlay.py", pruned, ovl, merged], log=log)
        fb.run([fb.PY, ovl / "apply_dense_overlay.py", pruned, merged], log=log)
        merged.unlink()
        fb.event("rl_overlay_built", seconds=round(time.time() - t))
    r = json.loads(receipt.read_text())
    shutil.copy(receipt, fb.OUT / "prep" / "OVERLAY_RECEIPT.json")
    if r.get("tensors") != RL_TENSORS:
        raise RuntimeError(f"RL overlay wrote {r.get('tensors')} tensors, expected {RL_TENSORS}")
    out = {"dir": RL_OVERLAY, "tensors": r["tensors"], "overlay_sha256": r.get("overlay_sha256"),
           "files_rewritten": len(r.get("files_rewritten", [])), "metadata": r.get("metadata"),
           "adapter": {k: v for k, v in json.loads((ovl / "adapter.json").read_text()).items() if k != "modules"}}
    fb.event("rl_overlay", **out)
    return out


def apply_final_overlay(out: str) -> dict:
    """FNX_ACC_FINAL_OVERLAY over the requanted checkpoint `out`, once (its OVERLAY_RECEIPT.json marks it done)."""
    import pathlib

    d = fb.MODELS / out
    src = pathlib.Path(FINAL_OVERLAY) if os.path.isabs(FINAL_OVERLAY) else fb.JOB / FINAL_OVERLAY
    receipt = d / "OVERLAY_RECEIPT.json"
    if not receipt.exists():
        t = time.time()
        fb.run([fb.PY, fb.JOB / "apply_dense_overlay.py", d, src], log=fb.OUT / "prep" / "final_overlay.log")
        fb.event("final_overlay_built", seconds=round(time.time() - t))
    r = json.loads(receipt.read_text())
    shutil.copy(receipt, fb.OUT / "prep" / "FINAL_OVERLAY_RECEIPT.json")
    if FINAL_TENSORS and r.get("tensors") != FINAL_TENSORS:
        raise RuntimeError(f"final overlay wrote {r.get('tensors')} tensors, expected {FINAL_TENSORS}")
    out_info = {"file": str(src), "tensors": r.get("tensors"), "overlay_sha256": r.get("overlay_sha256"),
                "files_rewritten": len(r.get("files_rewritten", [])), "metadata": r.get("metadata")}
    fb.event("final_overlay", **out_info)
    return out_info


def quant_dir(bits: int, hcd: bool = False, lmh8: bool = False, d4: bool = False) -> str:
    """_q8, _q8lm (+ lm_head), _q8hcd (+ HC down), _q8lmhcd (both): fnx_int8k's names for the same checkpoints;
    a d4 suffix for GDN/QSA at INT4."""
    return dp.QUANT if bits == 4 else dp.QUANT.replace("_q4", "_q8" + ("lm" if lmh8 else "") + ("hcd" if hcd else "")
                                                      + ("d4" if d4 else ""))


def prep(bits: int, hcd: bool = False, lmh8: bool = False, rep: bool = False, d4: bool = False) -> str:
    """Pruned keep-340 (or the -rep checkpoint) plus dense requant at `bits`. INT4 comes from fnx_dp2's own prep (same
    receipts and markers)."""
    if not (fb.done(dp.prep_marker()) and (fb.MODELS / dp.QUANT / "REQUANT_RECEIPT.json").exists()):
        dp.phase_prep()
    if rep and REPAIR_PATCH:  # a mask-only -rep arm (e.g. a REAP re-rank) has no patch
        apply_repair()
    if rep and RL_OVERLAY:
        apply_rl_overlay()
    out = quant_dir(bits, hcd, lmh8, d4)
    if bits != 4 and not (fb.MODELS / out / "REQUANT_RECEIPT.json").exists():
        d = fb.OUT / "prep"
        t = time.time()
        rc = fb.run([fb.PY, fb.JOB / "requant_dense.py", fb.MODELS / dp.PRUNED, fb.MODELS / out, "--bits", bits,
                     "--modules", dp.DENSE + (",lm_head" if lmh8 else "") + (",hc_down" if hcd else ""), "--clip"]
                    + (["--module-bits", "gdn=4,qsa=4"] if d4 else []), log=d / f"requant_{out}.log", check=False, timeout=3600)
        fb.event("requant", keep=dp.KEEP, bits=bits, d4=d4, rc=rc, seconds=round(time.time() - t))
        if not (fb.MODELS / out / "REQUANT_RECEIPT.json").exists():
            raise RuntimeError(f"requant --bits {bits} failed")
    if FINAL_OVERLAY and bits != 4:
        apply_final_overlay(out)
    return out


def targets() -> list:
    if PANEL == "targets30":
        return json.loads((fb.JOB / "targets30.json").read_text())
    ch = json.loads((fb.JOB / "arc-agi-2_evaluation_challenges.json").read_text())
    if PANEL == "eval120":  # the client orders its jobs itself (smallest tasks first)
        return [[t, i] for t in ch for i in range(len(ch[t]["test"]))]
    if PANEL == "eval60":  # every other eval120 task by size (eval60_task_ids.json): a full pass fits a 3-h box
        ids = json.loads((fb.JOB / "eval60_task_ids.json").read_text())["task_ids"]
        return [[t, i] for t in ids for i in range(len(ch[t]["test"]))]
    ids = json.loads((fb.JOB / "arc2_holdout30_task_ids.json").read_text())["task_ids"]
    return [[t, i] for t in ids for i in range(len(ch[t]["test"]))]


def arm(name: str) -> None:
    spec = arm_spec(name)
    bits, lanes = spec["bits"], spec["lanes"]
    d = fb.OUT / f"acc_{name}"
    d.mkdir(exist_ok=True)
    use_model(spec["rep"])
    model = prep(bits, spec["hcd"], spec["lmh8"], spec["rep"], spec["d4"])
    dp.EXTRA_ENV.update(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128", ARC2_FNX_PER_LAYER_EXPERTS="1")
    _, env, extra = dp.cfg("dp2_dp")
    per = -(-lanes // 2)
    sizes = sorted({1, 2, 4, 8, 12, 16} & set(range(1, per + 1)) | {max(1, per - 1), per})
    graphs = []
    if DECODE_GRAPHS:  # argparse: this later --compilation-config replaces fnx_server_argv's
        sizes = sorted({4, 8, 16, 24} & set(range(1, per + 1)) | {per})
    mtp = []
    if spec["mtp"]:  # a uniform decode step carries 1 + N tokens per lane (QSA, GDN, short-conv graph UNIFORM_BATCH)
        draft = fb.MODELS / "hybrid" / fb.MTP_DRAFT
        if not draft.exists():
            raise ValueError(f"-mtp{spec['mtp']}: no MTP drafter at {draft} (submit with FNX_DL_MTP=1)")
        sizes = sorted({g * (spec["mtp"] + 1) for g in sizes})
        mtp = ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": spec["mtp"],
                                                   "model": str(draft)})]
    if DECODE_GRAPHS:
        graphs = ["--compilation-config", json.dumps({"cudagraph_capture_sizes": sizes,
                                                      "cudagraph_mode": "FULL_DECODE_ONLY"})]
    if GEN_OVERRIDE:
        if spec["ltk"] and "top_k" in json.loads(GEN_OVERRIDE):
            raise ValueError(f"-ltk: FNX_ACC_GEN_OVERRIDE {GEN_OVERRIDE} changes top_k")
        mtp = mtp + ["--override-generation-config", GEN_OVERRIDE]
    fb.SPEC_MULT = spec["mtp"] + 1  # fnx_server_argv caps graph sizes at lanes per engine x this
    argv = fb.fnx_server_argv(fb.MODELS / model, dp.PORT, lanes, BATCHED or dp.batch_of("dp2_dp"), UTIL or dp.LANES_UTIL,
                              sizes, KV_DTYPE[spec["kv"]], extra_args=extra + (REASONING or (REASONING_ON if spec["acap"] else [])) + graphs + mtp, dp=2,
                              max_len=spec["max_len"])
    fb.SPEC_MULT = 1
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env, **dp.EXTRA_ENV}
    if KV_BLOCK:
        server_env["ARC2_FNX_KV_BLOCK"] = KV_BLOCK
    if spec["mtp"]:
        server_env["ARC2_FNX_UNQUANT_MOE"] = "triton"  # as fnx_int8k's MTP arms (lev-g)
    if INDEXER_SHARD:
        server_env["ARC2_FNX_INDEXER_SHARD"] = "1"
    if PREEMPT_LOG:
        (d / "preempt.jsonl").unlink(missing_ok=True)
        server_env["ARC2_FNX_PREEMPT_LOG"] = str(d / "preempt.jsonl")
    if spec["skip"]:
        server_env.update(ARC2_FNX_SKIP_EXPERTS=str(spec["skip"]), ARC2_FNX_SKIP_MIN_ROWS="8")
        if spec["skip_topk"]:
            server_env["ARC2_FNX_SKIP_TOPK"] = str(spec["skip_topk"])
    if spec["hcd"]:
        server_env["ARC2_FNX_QUANT_HC_DOWN"] = "1"
    if spec["lmh8"]:
        server_env["ARC2_FNX_QUANT_LM_HEAD"] = "1"
    if spec["embed"]:
        server_env["ARC2_FNX_EMBED_HOST"] = "1"
    if spec["fuse"]:  # skipfuse_check (the Triton refill vs the torch rule) first; if it fails, the torch rule serves
        chk = fb.run([fb.PY, fb.JOB / "skipfuse_check.py", d / "skipfuse.json"], log=d / "skipfuse.log",
                     env={**fb.ENV_BASE, "CUDA_VISIBLE_DEVICES": "0"}, check=False, timeout=1800)
        fb.event("skipfuse_check", arm=name, rc=chk)
        if chk == 0:
            server_env.update(ARC2_FNX_SKIP_FUSED="1", ARC2_FNX_SKIP_FUSED_CHECK="50")
    if spec["ltk"]:
        try:
            top_k = json.loads((fb.MODELS / model / "generation_config.json").read_text()).get("top_k")
        except (OSError, ValueError):
            top_k = None
        if not isinstance(top_k, int) or not 0 < top_k <= 64:
            raise ValueError(f"-ltk: generation_config top_k {top_k!r}, so top-64 logits would not be exact")
        server_env.update(ARC2_FNX_LOGITS_TOPK="64", ARC2_FNX_LOGITS_TOPK_CHECK="200")
    if spec["p2p"]:
        server_env.update(ARC2_FNX_P2P="ag,rs,ar", ARC2_FNX_P2P_CHECK="20",
                          ARC2_FNX_P2P_CTAS=os.environ.get("FNX_ACC_P2P_CTAS", "ag=8,rs=8,ar=16"))
        if spec["gate"]:
            server_env["ARC2_FNX_P2P_GATE"] = "rs"
    elif spec["gate"]:
        raise ValueError(f"arm {name!r}: -gate needs -p2p")
    if spec["pl"]:
        table = fb.JOB / "placement_keep340_tau.json"
        if not table.exists():
            raise ValueError("-pl: placement_keep340_tau.json is not in the bundle")
        server_env["ARC2_FNX_EXPERT_PLACEMENT"] = str(table)
    if spec["mix"]:
        server_env["ARC2_FNX_W8A16"] = "mix"
        if (fb.JOB / "w8a16_configs.json").exists():
            server_env["ARC2_FNX_W8A16_CONFIG"] = str(fb.JOB / "w8a16_configs.json")
    if spec["kv"] == "bf16kv":
        server_env.pop("ARC2_FNX_QSA_FP8KV", None)   # bf16 KV in the QSA layers too, as Jack's bf16kv arms
    # FNX_ACC_SERVER_ENV="K=V,K=V" (24-Oct crash hunt): extra server env, last; an empty value drops the key. Split
    # only at a comma that starts the next KEY=, so a value may hold commas (ARC2_FNX_QSA_SPARSE=4:64,2,33,1;...)
    for kv in filter(None, re.split(r",(?=\s*[A-Za-z_]\w*=)", os.environ.get("FNX_ACC_SERVER_ENV", ""))):
        k, _, v = kv.partition("=")
        if v:
            server_env[k.strip()] = v
        else:
            server_env.pop(k.strip(), None)
    if server_env.get("ARC2_FNX_HOST_TIER") and not server_env.get("ARC2_FNX_HOST_TIER_LOG"):
        # host_tier.py / state_reload.py event log, summarised into summary["host_tier"] / ["state_reload"]
        (d / "host_tier.jsonl").unlink(missing_ok=True)
        server_env["ARC2_FNX_HOST_TIER_LOG"] = str(d / "host_tier.jsonl")
    if os.environ.get("FNX_ACC_EAGER") == "1":  # probes whose Python hooks must run every decode step (no graphs)
        argv.append("--enforce-eager")
    if spec["ssm32"]:
        argv[argv.index("--mamba-ssm-cache-dtype") + 1] = "float32"
    if spec["hum"]:
        argv[argv.index("--moe-backend") + 1] = "humming"
        nv = dp.nvrtc_env()
        fb.event("nvrtc", arm=name, ok=nv.pop("_NVRTC_OK", None))
        server_env.update(nv)
    if spec["pause"]:
        chk = fb.run([fb.PY, fb.JOB / "check_pause_in_place.py", d / "pause_check.json"], log=d / "pause_check.log",
                     check=False, timeout=1800)
        fb.event("pause_check", arm=name, rc=chk)
        if chk != 0:
            (d / "summary.json").write_text(json.dumps({"arm": name, "error": "check_pause_in_place failed"}) + "\n")
            fb.mark(f"acc_{name}", ok=False, reason="pause check")
            return
        (d / "pause.jsonl").unlink(missing_ok=True)
        server_env.update(ARC2_FNX_PAUSE_IN_PLACE="1", ARC2_FNX_PAUSE_LOG=str(d / "pause.jsonl"),
                          ARC2_FNX_PAUSE_ADMIT=spec["pause_admit"])
    if spec["slots"]:
        server_env["ARC2_FNX_STATE_SLOTS"] = STATE_SLOTS
    if spec["roll"]:
        (d / "roll.jsonl").unlink(missing_ok=True)
        parts = (ROLL.split(",") + ["0"])[:3]  # keep, head, roll_at (0: the window - 64)
        if spec["roll_refresh"]:
            parts.append(str(spec["roll_refresh"]))
        server_env.update(ARC2_FNX_ROLL=",".join(parts), ARC2_FNX_ROLL_LOG=str(d / "roll.jsonl"))
    if PRE_SCRIPT:
        rc = fb.run([fb.PY, fb.JOB / PRE_SCRIPT, d / "pre_script.json"], log=d / "pre_script.log",
                    check=False, timeout=1800)
        fb.event("pre_script", arm=name, script=PRE_SCRIPT, rc=rc)
    if GPUS == 1:
        argv = single_gpu(argv, server_env, lanes, spec["mtp"] + 1)
        fb.event("single_gpu", arm=name, argv=" ".join(argv[1:])[:2000])
    if KPROF:
        prof = fb.TMP / f"kprof_{name}"
        shutil.rmtree(prof, ignore_errors=True)
        prof.mkdir(parents=True)
        argv += ["--profiler-config", json.dumps({
            "profiler": "torch", "torch_profiler_dir": str(prof), "torch_profiler_with_stack": False,
            "torch_profiler_dump_cuda_time_total": False, "max_iterations": int(KPROF.split(";")[0].split(":")[3]),
            "ignore_frontend": True})]
    ready = fb.start_server(argv, d / "server.log", env_extra=server_env, port=dp.PORT)
    summary = {"arm": name, "panel": PANEL, "thinking_budget": THINK, "model": model, "dense_bits": bits, "kv": KV_DTYPE[spec["kv"]],
               "mamba_ssm": "float32" if spec["ssm32"] else "bfloat16", "moe": "humming" if spec["hum"] else "marlin",
               "lanes": lanes, "graph_sizes_per_engine": sizes, "batched_tokens": BATCHED or dp.batch_of("dp2_dp"),
               "cudagraph_mode": "FULL_DECODE_ONLY" if DECODE_GRAPHS else "default", "util": UTIL or dp.LANES_UTIL,
               "mtp_draft_tokens": spec["mtp"],
               "max_model_len": spec["max_len"], "max_tokens": MAX_TOKENS, "indexer": "fp8" if dp.attn_args() else "bf16", "server_ready_seconds": ready,
               "argv": " ".join(map(str, argv[1:])),
               "extra_env": {k: v for k, v in server_env.items() if k.startswith(("VLLM_", "ARC2_"))}}
    summary.update(gen_override=GEN_OVERRIDE, second_guess=SECOND_GUESS)
    if spec["rep"]:
        summary["repair"] = {"mask": REPAIR_MASK, "patch": REPAIR_PATCH, "pruned": dp.PRUNED}
        if RL_OVERLAY:
            summary["rl_overlay"] = json.loads((fb.OUT / "prep" / "OVERLAY_RECEIPT.json").read_text())
        if FINAL_OVERLAY:
            summary["final_overlay"] = json.loads((fb.OUT / "prep" / "FINAL_OVERLAY_RECEIPT.json").read_text())
    summary.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    if not ready:
        fb.stop_server()
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.mark(f"acc_{name}", ok=False, reason="server")
        return
    fb.smoke(dp.BASE, d / "smoke.json")
    if server_env.get("ARC2_FNX_STATE_RELOAD"):
        summary["reload_smoke"] = reload_smoke()
        if os.environ.get("FNX_ACC_SMOKE_ONLY") == "1":  # the reload check alone, no client window
            fb.stop_server()
            if (d / "host_tier.jsonl").exists():
                summary.update(host_tier_stats(d / "host_tier.jsonl"))
            (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
            fb.mark(f"acc_{name}", ok="error" not in summary["reload_smoke"])
            return
    if KPROF:
        kprof(name, d, model, summary, argv, server_env)
        return
    if RWTEST:  # rolling_window_test.py on the bundled capped traces instead of the eval client
        sampler = fb.vllm_metrics.Sampler(dp.BASE, d / "metrics.jsonl")
        sampler.start()
        t0 = time.time()
        fb.event("rwtest_start", arm=name, traces=RWTEST)
        with open(d / "rwtest.log", "a") as fh:
            try:
                rc = subprocess.run([sys.executable, "-u", str(fb.JOB / RWTEST_SCRIPT), dp.BASE,
                                     str(fb.JOB / RWTEST), str(d / "rwtest.jsonl")] + RWTEST_ARGS,
                                    stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE,
                                    timeout=RWTEST_MINUTES * 60 or None).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        t1 = time.time()
        sampler.stop()
        fb.stop_server()
        n = sum(1 for l in (d / "rwtest.jsonl").read_text().splitlines() if l.strip()) if (d / "rwtest.jsonl").exists() else 0
        if spec["roll"] and (d / "roll.jsonl").exists():
            ev = [json.loads(l) for l in (d / "roll.jsonl").read_text().splitlines() if l.strip()]
            summary["roll"] = {k: sum(e.get("event") == k for e in ev) for k in ("install", "hold", "snap", "roll", "skip", "ops")}
            summary["roll"]["op_errors"] = sum(1 for e in ev if e.get("event") == "ops" and "error" in e)
        summary.update(rwtest=RWTEST, rwtest_args=RWTEST_ARGS, rwtest_rc=rc, rwtest_records=n,
                       rwtest_seconds=round(t1 - t0), whole_run=fb.vllm_metrics.window(sampler.samples, t0 + 60, t1))
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.event("arm_done", arm=name, rwtest_records=n, rc=rc)
        fb.mark(f"acc_{name}", ok=n > 0)
        return
    tg = d / "targets.json"
    tg.write_text(json.dumps(targets()) + "\n")
    timed = WINDOW > 0
    secs = int(WINDOW * 60) if timed else int(min(MINUTES * 60, fb.left() - 900))
    conc = int(CONCURRENCY) if CONCURRENCY else (lanes + 1 if timed else min(30, lanes))
    if timed:  # one clean window: a Spot restart reruns it whole instead of resuming a cut one
        shutil.rmtree(d / "client", ignore_errors=True)
        for f in ("metrics.jsonl", "client.log"):
            (d / f).unlink(missing_ok=True)
    cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_evaluation_challenges.json",
           "--out", d / "client", "--targets", tg, "--base-url", dp.BASE, "--model", "fnx", "--effort", "xhigh",
           "--max-tokens", MAX_TOKENS, "--attempts", 1, "--concurrency", conc, "--seed-base", 20261021,
           "--template", fb.JOB / "arcprize_system_prompt.txt", "--deadline-seconds", secs,
           "--hard-deadline-seconds", secs if timed else secs + 900, "--stream-tokens-per-second", "0.0",
           "--min-useful-tokens", 49152, "--chain-tests", "--context-tokens", 81920, "--save-traces"] + \
        ([] if timed else ["--resume"]) + (["--thinking-budget", THINK] if THINK else [])
    if MAX_TOKENS > 65536:
        cmd[cmd.index("--context-tokens") + 1] = max(81920, spec["max_len"])
    if ENTRY:
        cmd[cmd.index("--context-tokens") + 1] = spec["max_len"]
        if timed:
            cmd[cmd.index("--deadline-seconds") + 1] = max(60, secs - 1500)
            cmd[cmd.index("--hard-deadline-seconds") + 1] = max(60, secs - 60)
        if SECOND_GUESS:
            cmd += ["--second-guess", "--second-guess-max-tokens", 16384]
    cmd += CLIENT_EXTRA + (["--adaptive-cap", 65536] if spec["acap"] and "--adaptive-cap" not in CLIENT_EXTRA else [])
    sampler = fb.vllm_metrics.Sampler(dp.BASE, d / "metrics.jsonl")
    sampler.start()
    t0 = time.time()
    fb.event("client_start", arm=name, outputs=len(targets()), deadline_seconds=secs, concurrency=conc, timed=timed)
    with open(d / "client.log", "a") as fh:
        try:  # a timed window ends at secs: the kill aborts the requests in flight, records.jsonl keeps the finished
            rc = subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE,
                                timeout=secs if timed else None).returncode
        except subprocess.TimeoutExpired:
            rc = "window_end"
    t1 = time.time()
    sampler.stop()
    summary["server_alive_at_end"] = fb.SERVER.get("p") is not None and fb.SERVER["p"].poll() is None
    fb.stop_server()
    recs = d / "client" / "records.jsonl"
    rows = [json.loads(l) for l in recs.read_text().splitlines() if l.strip()] if recs.exists() else []
    # kv_usage_* sum both DP engines' fractions (2.0 = both pools full)
    summary.update(entry_client=ENTRY, client_extra=CLIENT_EXTRA, reasoning_config=bool(REASONING) or spec["acap"], adaptive_cap=spec["acap"])
    summary.update(client_rc=rc, client_seconds=round(t1 - t0), window_minutes=WINDOW or None, concurrency=conc,
                   whole_run=fb.vllm_metrics.window(sampler.samples, t0 + 60, t1),
                   steady=fb.vllm_metrics.window(sampler.samples, t0 + STEADY_FROM, t1) if t1 - t0 > STEADY_FROM + 300
                   else {}, records=len(rows),
                   completion_tokens=sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows),
                   finish_counts={k: sum(1 for r in rows if r.get("finish") == k) for k in ("stop", "length")},
                   parsed=sum(1 for r in rows if r.get("parsed")))
    if spec["pause"]:
        summary["pause"] = pause_stats(d / "pause.jsonl")
    if (d / "host_tier.jsonl").exists():
        summary.update(host_tier_stats(d / "host_tier.jsonl"))
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.event("arm_done", arm=name, records=len(rows), parsed=summary["parsed"], finish=summary["finish_counts"],
             gen_tok_s=summary["whole_run"].get("gen_tok_s"), steady_tok_s=summary["steady"].get("gen_tok_s"), rc=rc)
    fb.mark(f"acc_{name}", ok=bool(rows))


def reload_smoke() -> dict:
    """ARC2_FNX_STATE_RELOAD arms (state_reload.py, 31-Oct): a short no-think turn saved on engine 0, then one
    continuation twice at temperature 0 on that engine, once reloading the save and once prefilled in full. A good
    reload gives the same greedy tokens (prefill and decode kernels may differ in the last bits, so a late split is
    possible) and near-equal logprobs; a broken one diverges at once."""
    import urllib.request

    def post(path, body):
        req = urllib.request.Request(dp.BASE + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-data-parallel-rank": "0"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    out = {}
    try:
        kw = {"model": "fnx", "chat_template_kwargs": {"enable_thinking": False}}
        msgs = [{"role": "user", "content": "List the first ten prime numbers, separated by commas."}]
        a = post("/v1/chat/completions", {**kw, "messages": msgs, "max_tokens": 128, "temperature": 0,
                                          "return_token_ids": True,
                                          "vllm_xargs": {"arc2_save": "smoke-a", "arc2_save_uses": 1}})
        c = a["choices"][0]
        ids = list(a.get("prompt_token_ids") or []) + list(c.get("token_ids") or [])
        tok = lambda text: post("/tokenize", {"model": "fnx", "prompt": text, "add_special_tokens": False})["tokens"]  # noqa: E731
        im_end = tok("<|im_end|>")
        if ids[-len(im_end):] != im_end:
            ids += im_end
        with_gen = post("/tokenize", {**kw, "messages": msgs, "add_generation_prompt": True})["tokens"]
        without = post("/tokenize", {**kw, "messages": msgs, "add_generation_prompt": False})["tokens"]
        prompt = ids + tok("\n<|im_start|>user\nNow give their sum, then their product.<|im_end|>\n") + \
            with_gen[len(without):]
        body = {"model": "fnx", "prompt": prompt, "max_tokens": 48, "temperature": 0, "logprobs": 1,
                "return_token_ids": True, "skip_special_tokens": False}
        r1 = post("/v1/completions", {**body, "vllm_xargs": {"arc2_load": "smoke-a"}})["choices"][0]
        r2 = post("/v1/completions", body)["choices"][0]
        r3 = post("/v1/completions", body)["choices"][0]  # fresh again: the run-to-run floor at this batch size

        def cmp(x, y):
            tx, ty = x.get("token_ids") or [], y.get("token_ids") or []
            n = min(len(tx), len(ty))
            match = next((i for i in range(n) if tx[i] != ty[i]), n)
            lx = (x.get("logprobs") or {}).get("token_logprobs") or []
            ly = (y.get("logprobs") or {}).get("token_logprobs") or []
            diffs = [abs(a - b) for a, b in zip(lx[:match], ly[:match]) if a is not None and b is not None]
            return match, n, round(max(diffs), 5) if diffs else None

        match, n, lpd = cmp(r1, r2)
        ff = cmp(r2, r3)
        out = {"turn_finish": c.get("finish_reason"), "saved_ids": len(ids), "prompt": len(prompt),
               "match_tokens": match, "of": n, "max_logprob_diff": lpd,
               "fresh_fresh": {"match_tokens": ff[0], "of": ff[1], "max_logprob_diff": ff[2]},
               "text_reload": (r1.get("text") or "")[:160], "text_fresh": (r2.get("text") or "")[:160],
               "text_fresh2": (r3.get("text") or "")[:160]}
    except Exception as exc:  # noqa: BLE001 - diagnosis only: the arm runs either way
        out["error"] = repr(exc)[:400]
    fb.event("reload_smoke", **out)
    return out


def host_tier_stats(path) -> dict:
    """host_tier.py / state_reload.py log totals: swaps, saves, loads, misses and skips by reason, per-engine last
    reload summaries."""
    with open(path) as fh:
        ev = [json.loads(l) for l in fh if l.strip()]
    count = lambda k: sum(1 for e in ev if e.get("event") == k)  # noqa: E731

    def why(k):
        c = {}
        for e in ev:
            if e.get("event") == k:
                c[e.get("why")] = c.get(e.get("why"), 0) + 1
        return dict(sorted(c.items(), key=lambda x: -x[1])[:8])

    last = {}
    for e in ev:
        if e.get("event") == "reload_summary":
            last[e.get("dp")] = e
    return {"host_tier": {k: count(k) for k in ("out", "commit", "in", "stock", "fallback", "in_error")},
            "state_reload": {"saves": count("save"), "loads": count("load_in"), "commits": count("load"),
                             "load_tokens": sum(e.get("c", 0) for e in ev if e.get("event") == "load_in"),
                             "misses": why("load_miss"), "save_skips": why("save_skip"), "in_errors": count("in_error"),
                             "evicted": count("evict"), "expired": count("expire"), "last_summary": last}}


def kprof(name: str, d, model: str, summary: dict, argv: list, server_env: dict) -> None:
    """FNX_ACC_KPROF: per point, deep synthetic lanes, a 60 s decode window once all are resident, then the torch
    profile. vLLM's profiler runs once per server, so every point after the first restarts the server (same argv)."""
    prof = fb.TMP / f"kprof_{name}"
    summary["kprof"] = []
    for i, point in enumerate(p for p in KPROF.split(";") if p):
        lanes, depth, gen, iters = (int(x) for x in point.split(":"))
        pd = d / f"kprof_{lanes}x{depth // 1000}k"
        pd.mkdir(exist_ok=True)
        if (pd / "point.json").exists():  # done before a Spot restart
            summary["kprof"].append(json.loads((pd / "point.json").read_text()))
            continue
        if i and fb.SERVER.get("p") is None:
            shutil.rmtree(prof, ignore_errors=True)
            prof.mkdir(parents=True)
            if not fb.start_server(argv, pd / "server.log", env_extra=server_env, port=dp.PORT):
                summary["kprof"].append({"lanes": lanes, "depth": depth, "error": "server"})
                continue
            fb.smoke(dp.BASE, pd / "smoke.json")
        summary["kprof"].append(kprof_point(name, pd, model, prof, lanes, depth, gen, iters))
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.mark(f"acc_{name}", ok=any(p.get("traces") for p in summary["kprof"]))


def kprof_point(name: str, pd, model: str, prof, lanes: int, depth: int, gen: int, iters: int) -> dict:
    path = fb.TMP / f"kprof_prompts_{depth}_{lanes}.json"
    if not path.exists():  # built in the venv, where the real tokenizer is
        code = ("import json, sys, pathlib\nsys.path.insert(0, %r)\nimport depth_load\n"
                "p = depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), %d, %d)\n"
                "json.dump(p, open(%r, 'w'))\n") % (str(fb.JOB), str(fb.JOB / "arc-agi-2_evaluation_challenges.json"),
                                                     str(fb.MODELS / model), lanes, depth, str(path))
        fb.run([fb.PY, "-c", code], log=pd / "prompts.log", check=False)
    prompts = json.loads(path.read_text())
    sampler = fb.vllm_metrics.Sampler(dp.BASE, pd / "metrics.jsonl")
    sampler.start()
    t0 = time.time()
    threading.Thread(target=fb.depth_load.run_level, daemon=True,
                     args=(dp.BASE, "fnx", prompts, lanes, 7200, gen, pd / "requests.jsonl", True)).start()
    res_s = fb.wait_resident(dp.BASE, lanes, 2700)
    fb.event("kprof_resident", arm=name, lanes=lanes, depth=depth, seconds=res_s)
    time.sleep(60)
    t_prof, note = time.time(), {}
    try:
        fb.post(dp.BASE + "/start_profile")
        time.sleep(30)
        try:
            fb.post(dp.BASE + "/stop_profile")
        except Exception as exc:  # noqa: BLE001 - already stopped itself at max_iterations
            note["stop"] = repr(exc)[:200]
    except Exception as exc:  # noqa: BLE001
        note["error"] = repr(exc)[:300]

    def traces():
        return sorted(p for p in prof.rglob("*.pt.trace.json*") if p.is_file())

    t = time.time()
    while time.time() - t < 600:  # the ranks write their traces after the profiler stops
        sizes = [p.stat().st_size for p in traces()]
        time.sleep(15)
        if len(sizes) >= 4 and sizes == [p.stat().st_size for p in traces()]:
            break
    w = fb.vllm_metrics.window(sampler.samples, t0 + res_s, t_prof)
    sampler.stop()
    alive = fb.SERVER.get("p") is not None and fb.SERVER["p"].poll() is None
    fb.stop_server()
    found = traces()
    if found:
        fb.run([sys.executable, fb.JOB / "prof_k8.py", prof, pd / "profile.json", "--iterations", iters],
               log=pd / "profile.log", check=False, timeout=1800)
        (pd / "traces").mkdir(exist_ok=True)
        kept = 0
        for p in sorted(found, key=lambda p: p.stat().st_size):
            if kept + p.stat().st_size < 400e6:
                shutil.copy2(p, pd / "traces" / p.name)
                kept += p.stat().st_size
    res = {"lanes": lanes, "depth": depth, "gen": gen, "iters": iters, "resident_seconds": res_s, "window": w,
           "traces": len(found), "server_alive_at_end": alive, **note}
    try:
        res["profile"] = [{k: r.get(k) for k in ("file", "span_ms_per_iter", "gpu_busy_frac", "families_ms_per_iter")}
                          for r in json.loads((pd / "profile.json").read_text())]
    except (OSError, ValueError):
        pass
    (pd / "point.json").write_text(json.dumps(res, indent=1) + "\n")
    shutil.rmtree(prof, ignore_errors=True)
    prof.mkdir(parents=True)
    fb.event("kprof_done", arm=name, lanes=lanes, depth=depth, gen_tok_s=w.get("gen_tok_s"),
             running=w.get("running_mean"), accept_len=w.get("spec_accept_len"), traces=len(found))
    return res


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_acc_k340", arms=ARMS, panel=PANEL, minutes=MINUTES, lanes=LANES)
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        dp.phase_entry()
        dp.set_keep(340, "keep340_tau.json", True)
        for name in ARMS:
            if fb.done(f"acc_{name}"):
                fb.event("skip_done", phase=f"acc_{name}")
                continue
            if fb.left() < max(1800, WINDOW * 60 + 1200):  # a timed window needs boot + the whole window
                fb.event("skip_budget", phase=f"acc_{name}", left=round(fb.left()))
                continue
            t = time.time()
            fb.event("phase_start", phase=f"acc_{name}")
            try:
                arm(name)
            except Exception as exc:  # noqa: BLE001 - the next arm still runs
                fb.event("phase_error", phase=f"acc_{name}", error=repr(exc)[:500])
                fb.stop_server()
            fb.event("phase_end", phase=f"acc_{name}", seconds=round(time.time() - t))
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
