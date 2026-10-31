#!/usr/bin/env python3
"""DP2 x TP2 + EP4 for Flash-Next on 4x L4: exactness vs TP4 and the most resident lanes (keep-384 by default).

A copy of jobs/fnx_lanes/fnx_lanes.py (the shared original stays unchanged) with DP2 x TP2 configs ("full_dp2") and a
TP4-vs-DP2 teacher-forced replay. Every config is the full INT4 stack: INT4 dense + HC up (requant_dense), INT4 (K4V4)
QSA KV, FP8 indexer cache. Stock vLLM 0.30 refuses DP x TP>1 with expert parallel for Qwen4Exp; the plugin
arc2_fnx_plugins.dp_tp_moe (ARC2_FNX_DPTP_MOE=sp|dp, registered here by the arc2_fnx_dptp_entry wheel) lifts that:
  sp  vLLM's sequence-parallel MoE (AG/RS over all 4 EP ranks on per-TP-rank chunks), Qwen4Exp guard lifted
  dp  sequence-parallel MoE off (AG/RS over the DP group, then the stock TP all-reduce)

Phases (results under /kaggle/working/<phase>/; done phases are skipped on resume):
  env, dl        fnx_boot helpers (venv + vLLM 0.30 + plugin wheels; hybrid checkpoint), then the entry wheel and a
                 CPU self-check of the plugin against the installed vLLM (selfcheck.json)
  prep           prune to keep-N + INT4 requant of the dense projections and HC up
  tf_tp4         TP4 replay server (util 0.80): 12 prompts at 1.5k / 6k / 20k tokens, greedy 192 tokens, teacher-forced
                 logprobs at 4 and 1 concurrent requests (tf4 vs tf1 = the batching noise floor). The reference.
  tf_dp2_<mode>  DP2 x TP2 replay servers: the same greedy prompts, teacher-forced over the TP4 ids, drift vs TP4
  lanes_*        util-0.96 servers, order: every DP2 mode's equal-lane boot, the best DP2 mode's fit, TP4. Each
                 records the KV pool and host
                 RSS (the PLE table is pinned host memory), then decode tok/s while every lane is resident at
                   - equal lanes (24, 16) at one shorter depth where 24 lanes fit on TP4 too, 4k generations, and
                   - the resident fit at 59k + 8k (the deciding number).
                 DP2 (prefill chunk FNX_DP2_BATCH=4096 per engine; 8192 OOMed in the QSA indexer at 59k):
                   lanes_dp2_<mode>      equal lanes, small graphs; gives the pool
                   lanes_dp2_<mode>_fit  the fit, graphs at exactly the per-engine lane counts (_fit94: one retry at
                                         util 0.94 if the engine dies)
                 Only the mode with the higher projected aggregate at its fit (24-lane rate x fit lanes) gets the
                 fit boot (FNX_DP2_FIT_ALL=1: every mode).
                 TP4 (chunk 8192): lanes_tp4 = fit + equal lanes (graphs from FNX_DP2_TP4_POOL or the replay
                 prediction); lanes_tp4cal = 24 lanes only, to calibrate a DP2-only box against a TP4 box.
                 FNX_DP2_PLAN=fit64 (64k cap only): lanes_dp2_probe (pool only), then lanes_dp2_<mode>_fit for every
                 mode, then TP4 (use FNX_DP2_TP4_EQ_LANES= for no equal-lane levels).
                 FNX_DP2_PLAN=verify: the re-prefill OOM fix (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=FNX_DP2_INDEXER_MB,
                 default 128) on DP2 dp keep-384 at its fit, run to completion, then fit + 4 lanes for 20 min (forced
                 preemptions); then keep-340 uneven (keep340_tau.json) at its fit (FNX_DP2_VERIFY_340=0 skips it;
                 FNX_DP2_VERIFY_384=0 skips keep-384; FNX_DP2_POOL_HINT_340 = its measured pool, for exact graphs).
                 FNX_DP2_DIAG=1: preemption log + indexer headroom probe (oom_margin) per server.
                 FNX_DP2_PLAN=int3: keep-340 tau with Son's INT3 expert overlay (requant_experts.py, FNX_DP2_INT3_LAYERS,
                 default 6-23,40-43; humming serves the 3-bit layers) vs INT4, DP2 dp at the 64k fit, in
                 FNX_DP2_INT3_ARMS order (int3,int4). Use with FNX_DP2_INDEXER=bf16 (the corruption-safe cache).
Env: FNX_DP2_KEEP (384), FNX_DP2_MASK (keep<N>_speedonly.json), FNX_DP2_MODES ("sp,dp"), FNX_DP2_REPLAY (1),
     FNX_DP2_TP4_LANES (1 | cal | 0), FNX_DP2_TP4_POOL (tokens), FNX_DP2_TP4_EQ_LANES, FNX_DP2_BATCH (4096),
     FNX_DP2_EQ_LANES ("24,16"), FNX_DP2_EQ_DEPTH (cap, 32000), FNX_DP2_EQ_GEN (4096),
     FNX_DP2_ENGRAM (replica: each DP engine pins its own TP-sharded PLE table | shm: dp_shared_memory, needs
     /dev/shm | across: embedding_across_dp), FNX_DP2_GATE (1: no lanes for a mode whose replay drift is far above
     the noise floor), FNX_LANES_MAX (64).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

from pathlib import Path

import fnx_boot as fb

KEEP = int(os.environ.get("FNX_DP2_KEEP", "384"))
MASK = os.environ.get("FNX_DP2_MASK", f"keep{KEEP}_speedonly.json")
DENSE = "gdn,qsa,hc_up"  # lm_head: stock Qwen4Exp builds it unquantized
KV = "int4_per_token_head"
ATTN = ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
ENGRAM = {"replica": {"cpu_offload": True}, "shm": {"cpu_offload": True, "dp_shared_memory": True},
          "across": {"cpu_offload": True, "embedding_across_dp": True}}
BASE_ENV = {"ARC2_FNX_LOAD_DIAG": "1", "ARC2_FNX_QSA_FP8KV": "1", "ARC2_FNX_QUANT_HC": "1"}
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
PRUNED, QUANT = f"lanes_keep{KEEP}", f"lanes_keep{KEEP}_q4"
UNEVEN = False
DENSE_OVERLAY = None  # set_dense_overlay(): merged LoRA dense tensors written into the pruned checkpoint before requant (router_kd/sft.py)
ROUTERS = None  # set_routers(): KD-trained router rows replacing the pruned checkpoint's (router_kd/train.py, arc2-routers-v1)
EXTRA_ENV: dict = {}  # added to every server's env (the verify plan's indexer cap, per-layer experts)


def set_keep(keep: int, mask: str, uneven: bool = False) -> None:
    """Switch the model the next phases prep and serve (prep markers are per keep)."""
    global KEEP, MASK, PRUNED, QUANT, UNEVEN
    KEEP, MASK, UNEVEN = keep, mask, uneven
    tag = "" if mask == f"keep{keep}_speedonly.json" else "_" + mask.rsplit(".", 1)[0]
    PRUNED, QUANT = f"lanes_keep{keep}{tag}", f"lanes_keep{keep}{tag}_q4"


def set_routers(fname: str) -> None:
    """Serve KD-trained routers (a pruned-routers.safetensors for MASK, from router_kd/train.py) in place of the sliced originals;
    the model dirs get a tag so neither the prep markers nor the GCS cache mix them up with the plain prune."""
    global ROUTERS, PRUNED, QUANT
    import hashlib  # noqa: PLC0415

    ROUTERS = fname
    tag = "_r" + hashlib.sha256((fb.JOB / fname).read_bytes()).hexdigest()[:8]
    PRUNED, QUANT = PRUNED + tag, QUANT.replace("_q4", "") + tag + "_q4"


def set_dense_overlay(fname: str) -> None:
    """Serve merged SFT dense weights (router_kd/sft.py merged-dense.safetensors, applied by apply_dense_overlay.py after prune, so
    requant_dense quantizes the merged weights); model dirs tagged by the file's sha, like set_routers."""
    global DENSE_OVERLAY, PRUNED, QUANT
    import hashlib  # noqa: PLC0415

    DENSE_OVERLAY = fname
    src = fb.JOB / fname
    if src.is_dir():  # an RL LoRA adapter dir (adapter.json + adapter.safetensors): merged on the box at prep (Lattice 10-30, GB300 adapters)
        src = src / "adapter.safetensors"
    tag = "_d" + hashlib.sha256(src.read_bytes()).hexdigest()[:8]
    PRUNED, QUANT = PRUNED + tag, QUANT.replace("_q4", "") + tag + "_q4"


def apply_routers(model_dir) -> dict:
    """Overwrite <model_dir>/pruned-routers.safetensors with ROUTERS after checking names, shapes and dtype tensor by tensor."""
    from safetensors_raw import read_header  # noqa: PLC0415

    dst = model_dir / "pruned-routers.safetensors"
    new, old = read_header(fb.JOB / ROUTERS)[0], read_header(dst)[0]
    strip = lambda h: {k: (v["dtype"], v["shape"]) for k, v in h.items() if k != "__metadata__"}  # noqa: E731
    if strip(new) != strip(old):
        raise RuntimeError(f"{ROUTERS}: router tensors differ from the pruned checkpoint's (names/shapes/dtypes)")
    dst.unlink()
    shutil.copy2(fb.JOB / ROUTERS, dst)
    return {"routers": ROUTERS, "tensors": len(strip(new))}
LANES_UTIL = 0.96

_stock_argv = fb.fnx_server_argv


def _server_argv(*args, **kwargs):
    """fnx_boot's argv, with one --engram-config: ours (in extra_args) replaces the stock DP default
    (dp_shared_memory, which needs a /dev/shm the size of the PLE table)."""
    argv = _stock_argv(*args, **kwargs)
    idx = [i for i, x in enumerate(argv) if x == "--engram-config"]
    if len(idx) > 1:
        del argv[idx[0]:idx[0] + 2]
    return argv


fb.fnx_server_argv = _server_argv  # phase_fnx resolves it from the module at call time


def graphs(max_lanes: int):
    return [g for g in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 96) if g <= max_lanes]


def attn_args() -> list:
    """FP8 indexer cache unless FNX_DP2_INDEXER=bf16. INT4 KV + the FP8 indexer corrupts some requests in mixed-length
    prefill steps on this stack (Son's batchpair / blocksweep boxes, 20-Oct), so INT4 KV + BF16 indexer is the
    corruption-safe footing."""
    return list(ATTN) if os.environ.get("FNX_DP2_INDEXER", "fp8") == "fp8" else []


def cfg(label: str):
    """(dp, server env, extra argv) for tp4 | dp2_sp | dp2_dp."""
    if label == "tp4":
        return 1, dict(BASE_ENV), attn_args()
    mode = label.split("_", 1)[1]
    engram = ENGRAM[os.environ.get("FNX_DP2_ENGRAM", "replica")]
    return 2, {**BASE_ENV, "ARC2_FNX_DPTP_MOE": mode}, attn_args() + ["--engram-config", json.dumps(engram)]


def modes():
    return [m for m in os.environ.get("FNX_DP2_MODES", "sp,dp").split(",") if m]


# ---------------------------------------------------------------- env extras / prep
def phase_entry():
    """The entry-point wheel (registers dp_tp_moe with vLLM) and the plugin self-check. Re-run on every start: a
    preempted job resumes on a fresh VM whose venv phase_env rebuilds."""
    d = fb.OUT / "env"
    d.mkdir(exist_ok=True)
    wheels = sorted(fb.JOB.glob("arc2_fnx_dptp_entry-*.whl"))
    if not wheels:
        raise RuntimeError("arc2_fnx_dptp_entry wheel missing from the bundle")
    fb.run([sys.executable, "-m", "uv", "pip", "install", "--python", fb.PY, "--no-deps", "--reinstall", wheels[-1]],
           log=d / "pip_entry.log")
    for name, cmd in (("shm.txt", ["df", "-h", "/dev/shm"]), ("ipcs.txt", ["ipcs", "-l"])):
        fb.run(cmd, log=d / name, check=False)
    rc = fb.run([fb.PY, fb.JOB / "dptp_selfcheck.py"], log=d / "selfcheck.log", check=False, timeout=1200)
    lines = fb.tail(d / "selfcheck.log", 4)
    fb.event("dptp_selfcheck", rc=rc, result=[l[:300] for l in lines])


def phase_prep():
    d = fb.OUT / "prep"
    d.mkdir(exist_ok=True)
    if not (fb.MODELS / PRUNED / "PRUNE_RECEIPT.json").exists():
        t = time.time()
        fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / MASK, fb.MODELS / PRUNED]
               + (["--allow-uneven"] if UNEVEN else []), log=d / f"prune_{PRUNED}.log")
        if ROUTERS:
            fb.event("routers", **apply_routers(fb.MODELS / PRUNED))
        if DENSE_OVERLAY:  # fails the prep unless every overlay tensor replaces one of the same name, dtype and shape
            overlay = fb.JOB / DENSE_OVERLAY
            if overlay.is_dir():  # LoRA adapter dir: merge W + B·A·alpha/r from the pruned copy's own bf16 attention tensors first
                merged = Path("/tmp/arc2_merged_overlay.safetensors")
                fb.run([sys.executable, fb.JOB / "merge_lora_overlay.py", fb.MODELS / PRUNED, overlay, merged],
                       log=d / f"merge_{PRUNED}.log")
                fb.event("lora_merged", adapter=str(overlay), step=json.loads((overlay / "adapter.json").read_text()).get("step"))
                overlay = merged
            fb.run([sys.executable, fb.JOB / "apply_dense_overlay.py", fb.MODELS / PRUNED, overlay],
                   log=d / f"overlay_{PRUNED}.log")
            fb.event("dense_overlay", overlay=DENSE_OVERLAY, receipt=json.loads((fb.MODELS / PRUNED / "OVERLAY_RECEIPT.json").read_text()))
        fb.event("prune", keep=KEEP, seconds=round(time.time() - t))
    if not (fb.MODELS / QUANT / "REQUANT_RECEIPT.json").exists():
        t = time.time()
        rc = fb.run([fb.PY, fb.JOB / "requant_dense.py", fb.MODELS / PRUNED, fb.MODELS / QUANT, "--bits", 4,
                     "--modules", DENSE, "--clip"], log=d / f"requant_{QUANT}.log", check=False, timeout=3600)
        fb.event("requant", keep=KEEP, rc=rc, seconds=round(time.time() - t))
    if not (fb.MODELS / QUANT / "REQUANT_RECEIPT.json").exists():
        raise RuntimeError("requant failed")
    for f in ("PRUNE_RECEIPT.json", "REQUANT_RECEIPT.json"):
        if (fb.MODELS / QUANT / f).exists():
            shutil.copy2(fb.MODELS / QUANT / f, d / f"{QUANT}_{f}")
    fb.mark(prep_marker())


def prep_marker() -> str:
    return "prep" if PRUNED == "lanes_keep384" else f"prep_{PRUNED}"


# ---------------------------------------------------------------- replay
def phase_replay(name: str, label: str, mode: str):
    """Replay server (util 0.80, 4 lanes total, graphs 1/2/4) for one config. mode 'ref' (TP4) or 'cmp' (DP2)."""
    d = fb.OUT / name
    d.mkdir(exist_ok=True)
    dp, env, extra = cfg(label)
    model = fb.MODELS / QUANT
    ref_keep = fb.OUT / "tf_tp4" / "replay_ref_data.json"
    if mode == "cmp":
        if not ref_keep.exists():
            fb.event("replay_skip", name=name, reason="no TP4 reference")
            fb.mark(name, ok=False, reason="no reference")
            return
        if not (fb.TMP / "replay_ref.json").exists():  # resumed on a fresh VM: /tmp is empty
            shutil.copy2(ref_keep, fb.TMP / "replay_ref.json")
    argv = fb.fnx_server_argv(model, PORT, 4, fb.REPLAY_BATCHED, fb.REPLAY_UTIL, [1, 2, 4], KV, extra_args=extra,
                              dp=dp)
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env}
    fb.facts(d, "before")
    ready = fb.start_server(argv, d / "server.log", env_extra=server_env, port=PORT)
    summary = {"label": label, "dp": dp, "server_ready_seconds": ready, "argv": " ".join(map(str, argv[1:])),
               "util": fb.REPLAY_UTIL}
    summary.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    fb.facts(d, "after_load")
    summary["host_after_load"] = host_facts(d, "after_load")
    rep = None
    if ready:
        fb.event("kv_pool", name=name, **{k: v[:4] for k, v in summary.items() if k in fb.KV_RE})
        fb.smoke(BASE, d / "smoke.json")
        try:
            rep = fb.replay(BASE, d, model, mode)
        except Exception as exc:  # noqa: BLE001
            fb.event("replay_error", name=name, error=repr(exc)[:300])
        if mode == "ref" and (fb.TMP / "replay_ref.json").exists():
            shutil.copy2(fb.TMP / "replay_ref.json", ref_keep)
    fb.stop_server()
    if rep and mode == "cmp":  # fnx_boot names the comparison after its first use (FP8 vs BF16 KV)
        rep = {k.replace("fp8_vs_bf16", "dp2_vs_tp4"): v for k, v in rep.items()}
        (d / "drift.json").write_text(json.dumps(rep, indent=1) + "\n")
    summary["replay"] = rep
    summary["log_health"] = log_health(d / "server.log")
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.mark(name, ok=bool(rep))


def drift_verdict(mode: str) -> dict:
    """DP2 drift vs TP4 against TP4's own batching noise floor (tf4 vs tf1)."""
    try:
        ref = json.loads((fb.OUT / "tf_tp4" / "replay_ref.json").read_text())["noise_floor_tf4_vs_tf1"]
        cmp = json.loads((fb.OUT / f"tf_dp2_{mode}" / "drift.json").read_text())["dp2_vs_tp4_tf"]
    except (OSError, KeyError, ValueError):
        return {"ran": False}
    gross = (cmp["mean_abs_dlogprob"] > max(4 * ref["mean_abs_dlogprob"], 0.05)
             or cmp["argmax_flag_agreement"] < ref["argmax_flag_agreement"] - 0.02)
    return {"ran": True, "floor": ref, "dp2": cmp, "gross": gross,
            "ratio_mean": round(cmp["mean_abs_dlogprob"] / max(ref["mean_abs_dlogprob"], 1e-9), 2)}


# ---------------------------------------------------------------- host memory / worker health
def host_facts(d, tag: str) -> dict:
    """Per-process RSS (the CPU-offloaded PLE table is pinned host memory inside the workers' RSS) and the box's
    memory, after the server came up: under DP each engine pins its own TP-sharded copy of the 47.7 GB table.
    Diagnostics only: never the reason a phase fails."""
    try:
        return _host_facts(d, tag)
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


def _host_facts(d, tag: str) -> dict:
    procs = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            status = open(f"/proc/{p}/status").read()
            rss = next((int(x.split()[1]) for x in status.splitlines() if x.startswith("VmRSS:")), 0)
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")[:160]
            name = next((x.split(None, 1)[1] for x in status.splitlines() if x.startswith("Name:")), "")
        except OSError:
            continue
        procs.append({"pid": int(p), "rss_gib": round(rss / 2**20, 2), "name": name.strip(), "cmd": cmd})
    procs.sort(key=lambda r: -r["rss_gib"])
    mem = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "Cached", "Mlocked", "Unevictable", "Shmem", "AnonPages"):
                mem[k + "_gib"] = round(int(v.split()[0]) / 2**20, 1)
    except OSError:
        pass
    res = {"top_rss": procs[:10], "sum_rss_gib": round(sum(r["rss_gib"] for r in procs), 1), "meminfo": mem}
    (d / f"host_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    return {"sum_rss_gib": res["sum_rss_gib"], "top_rss_gib": [r["rss_gib"] for r in procs[:6]], **mem}


LOG_BAD = ("Traceback", "WorkerProc", "died", "Killed", "EngineCore failed", "CUDA error", "out of memory", "SIGBUS")


def log_health(log) -> dict:
    """Counts of the lines that mark a dead worker / engine in a server log."""
    try:
        text = open(log, errors="replace").read()
    except OSError:
        return {}
    return {k: text.count(k) for k in LOG_BAD if text.count(k)}


# ---------------------------------------------------------------- lanes
def gpu_gib() -> float:
    try:
        probe = json.loads((fb.OUT / "env" / "torch_probe.json").read_text().strip().splitlines()[-1])
        return min(probe["total_bytes"]) / 2**30
    except Exception:  # noqa: BLE001
        return 22.03


def predicted_pool(replay_phase: str, dp: int):
    """Box KV pool (tokens) at util 0.96, predicted from the replay boot's pool at util 0.80. Runs a little high
    (the 0.96 server profiles a bigger batch and captures more graphs)."""
    try:
        s = json.loads((fb.OUT / replay_phase / "summary.json").read_text())
        toks = [int(str(x).replace(",", "")) for x in s.get("kv_tokens") or []]
        gib = sorted(float(x) for x in s.get("kv_gib") or [])
    except (OSError, ValueError):
        return None
    if not toks or not gib:
        return None
    pool = sum(toks[:dp]) if len(toks) >= dp else toks[0] * dp
    kv = gib[len(gib) // 2]
    return pool * (kv + (LANES_UTIL - fb.REPLAY_UTIL) * gpu_gib()) / kv


def predicted_sizes(replay_phase: str, dp: int, max_lanes: int) -> list[int]:
    """Per-engine CUDA-graph sizes in a band around the fit level's lane count (reaching further down: the
    prediction runs high)."""
    pool = predicted_pool(replay_phase, dp)
    if not pool:
        return []
    fit = max(1, min(max_lanes, int(0.95 * pool / (fb.DEPTH + fb.GEN + 2000))))
    per = fit / dp
    band = {int(per) + k for k in (-4, -3, -2, -1, 0, 1, 2)}
    fb.event("predicted_fit", phase=replay_phase, pool=round(pool), fit=fit, per_engine=round(per, 1))
    return sorted(x for x in band if 1 <= x <= -(-max_lanes // dp))


EQ_LANES = [int(x) for x in os.environ.get("FNX_DP2_EQ_LANES", "24,16").split(",") if x]
EQ_GEN = int(os.environ.get("FNX_DP2_EQ_GEN", "4096"))  # equal-lane levels: a ~3-minute all-resident window


def eq_depth() -> int:
    """Prompt depth of the equal-lane levels: the same on every layout, and small enough that the most lanes stay
    resident on TP4 (the smaller pool). FNX_DP2_EQ_DEPTH caps it (default 32k)."""
    path = fb.OUT / "eq_depth.json"
    if path.exists():
        return json.loads(path.read_text())["depth"]
    cap = int(os.environ.get("FNX_DP2_EQ_DEPTH", "32000"))
    pool = predicted_pool("tf_tp4", 1)
    depth = cap
    if pool:
        depth = min(cap, int(0.93 * pool / max(EQ_LANES)) - EQ_GEN - 2000)  # 0.93: the prediction runs high
    depth = max(8000, depth // 1000 * 1000)
    path.write_text(json.dumps({"depth": depth, "tp4_pool_predicted": round(pool) if pool else None}) + "\n")
    return depth


def build_prompts(n: int, depth: int) -> list[str]:
    path = fb.TMP / f"prompts_{depth}_{n}.json"
    if not path.exists():  # built in the venv, where the real tokenizer is
        code = ("import json, sys, pathlib\nsys.path.insert(0, %r)\nimport depth_load\n"
                "p = depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), %d, %d)\n"
                "json.dump(p, open(%r, 'w'))\n") % (str(fb.JOB), str(fb.JOB / "arc-agi-2_training_challenges.json"),
                                                     str(fb.MODELS / QUANT), n, depth, str(path))
        fb.run([fb.PY, "-c", code], log=fb.OUT / "prompts.log", check=False)
    return json.loads(path.read_text())


def level_seconds(streams: int, depth: int) -> int:
    return int(min(3000, 420 + streams * depth / float(os.environ.get("FNX_PREFILL_TOKS", "1800"))))


def run_level(d, sampler, prompts, streams: int, depth: int, gen: int, seconds: int | None = None) -> dict:
    """One request per lane (no second prefill wave); decode tok/s from the moment every lane is resident to the
    first finish (as fnx_boot.phase_fnx). The level ends when every request finished or `seconds` passed."""
    seconds = seconds or level_seconds(streams, depth)
    t0 = time.time()
    tag = f"s{streams}_d{depth // 1000}k"
    stats = fb.depth_load.run_level(BASE, "fnx", prompts, streams, seconds, gen, d / f"requests_{tag}.jsonl",
                                    once=True)
    t1 = time.time()
    t_pf = fb.prefill_done_time(sampler.samples, t0, int(0.95 * streams * depth))
    t_res = fb.resident_time(sampler.samples, t0, streams)
    w0 = max(t_res or t_pf or t0 + 0.4 * seconds, t0 + 30)
    t_end = fb.resident_end(sampler.samples, t_res, streams) if t_res else None
    w = fb.vllm_metrics.window(sampler.samples, w0, min(t_end or t1, t1))
    recs = [json.loads(x) for x in (d / f"requests_{tag}.jsonl").read_text().splitlines() if x.strip()]
    ptoks = [r["prompt_tokens"] for r in recs if r.get("prompt_tokens")]
    res = {"streams": streams, "depth": depth, "gen": gen, "window": w, **stats, "level_seconds": round(t1 - t0),
           "prompt_tokens_mean": round(sum(ptoks) / len(ptoks)) if ptoks else None,
           "first_wave_prefill_seconds": round(t_pf - t0) if t_pf else None,
           "all_resident_seconds": round(t_res - t0) if t_res else None,
           "window_start_offset": round(w0 - t0), "window_end_offset": round(min(t_end or t1, t1) - t0)}
    tok = w.get("gen_tok_s")
    if tok:
        res["per_lane"] = round(tok / streams, 2)
        res["step_ms"] = round(1000 * streams / tok, 1)
    fb.event("dp2_level", name=d.name, streams=streams, depth=depth, gen_tok_s=tok, running=w.get("running_mean"),
             kv=w.get("kv_usage_max"), preempt=w.get("preemptions"), resident_s=res["all_resident_seconds"],
             window_s=w.get("seconds"))
    return {tag: res}


DP2_BATCH = int(os.environ.get("FNX_DP2_BATCH", "4096"))  # per DP engine: the box still prefills 8192 tokens / step
TP4_BATCH = 8192
SMALL_GRAPHS = [1, 2, 4]


def batch_of(label: str) -> int:
    """Prefill chunk (max-num-batched-tokens) per engine. A DP2 engine runs a chunk on 2 GPUs instead of 4 and its
    MoE dispatch gathers both engines' tokens, so at 8192 its activation peak per GPU is ~2x TP4's. That peak is
    what was left for KV (2.09 GiB/GPU at util 0.96), and at 59k depth the QSA indexer's prefill logits (not in the
    startup profile) ran a rank out of memory (lanes_dp2_sp on arc2fnx-dp2-k384-1020a)."""
    return TP4_BATCH if label == "tp4" else DP2_BATCH


def fit_of(pool: int, max_lanes: int) -> int:
    return max(1, min(max_lanes, int(0.95 * pool / (fb.DEPTH + fb.GEN + 2000)))) if pool else 8


def fit_sizes(fit: int, dp: int) -> list[int]:
    """Exact per-engine graph sizes for a fit level: the per-engine share and its neighbours. The fit boot's pool moves
    by a lane or two from the boot it was sized on (fewer, bigger graphs; DP balancing can put one more lane on an
    engine), and a lane count above the largest captured size would run without graphs."""
    per = -(-fit // dp)
    return sorted({max(1, per + k) for k in (-2, -1, 0, 1, 2)})


def phase_lanes(name: str, label: str, sizes, eq_lanes, fit: bool, util: float = LANES_UTIL, over_admit: int = 0,
                over_seconds: int = 1200, resize: bool = False, model: str | None = None,
                env_extra: dict | None = None) -> dict:
    """One server: the KV pool and host RSS, then the equal-lane levels (eq_lanes at eq_depth(), 4k generations)
    and, if fit, the resident fit at 59k + 8k, run until every request finished (so the end-of-level preemptions,
    when the KV fills, are exercised). over_admit > 0 then runs fit + over_admit lanes at 59k + 8k for at most
    over_seconds: forced preemptions and re-prefills at deep context. Graph sizes are per engine. resize: if the
    measured fit needs per-engine graph sizes that were not captured, stop before any level and return
    {"resize": sizes}. FNX_DP2_DIAG=1 adds the preemption log and the indexer headroom probe. Returns the summary."""
    d = fb.OUT / name
    d.mkdir(exist_ok=True)
    dp, env, extra = cfg(label)
    max_lanes = int(os.environ.get("FNX_LANES_MAX", "64"))
    eq = eq_depth()
    # fnx_server_argv caps box-total sizes at the per-engine share; ours are per engine already
    model = model or QUANT
    argv = fb.fnx_server_argv(fb.MODELS / model, PORT, max_lanes, batch_of(label), util, sorted(set(sizes)), KV,
                              extra_args=extra, dp=dp)
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env, **EXTRA_ENV, **(env_extra or {})}
    if os.environ.get("FNX_DP2_DIAG") == "1":
        server_env.update(ARC2_FNX_PREEMPT_LOG=str(d / "preempt.jsonl"), ARC2_FNX_OOM_MARGIN=str(d / "margin"))
    fb.facts(d, "before")
    ready = fb.start_server(argv, d / "server.log", env_extra=server_env, port=PORT)
    summary = {"label": label, "dp": dp, "server_ready_seconds": ready, "argv": " ".join(map(str, argv[1:])),
               "util": util, "batch": batch_of(label), "eq_depth": eq, "graph_sizes": sorted(set(sizes)),
               "model": model, "indexer": "fp8" if attn_args() else "bf16",
               "extra_env": {k: v for k, v in server_env.items()
                             if k.startswith(("VLLM_", "ARC2_", "HUMMING_")) or k == "LD_LIBRARY_PATH"}}
    summary.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    fb.facts(d, "after_load")
    summary["host_after_load"] = host_facts(d, "after_load")
    if not ready:
        fb.stop_server()
        summary["log_health"] = log_health(d / "server.log")
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.mark(name, ok=False, reason="server")
        return summary
    try:
        pools = [int(str(x).replace(",", "")) for x in summary["kv_tokens"]]
        pool = sum(pools[:dp]) if dp > 1 else pools[0]  # one "GPU KV cache size" line per engine
    except (KeyError, IndexError, ValueError):
        pool = 0
    fit_n = fit_of(pool, max_lanes)
    summary.update(pool=pool, resident_fit=fit_n)
    fb.event("kv_pool", name=name, pool=pool, fit=fit_n, host=summary["host_after_load"],
             **{k: v[:4] for k, v in summary.items() if k in fb.KV_RE})
    need = {-(-n // dp) for n in ([fit_n] if fit else []) + ([fit_n + over_admit] if over_admit else [])}
    need |= {n // dp for n in ([fit_n] if fit else []) + ([fit_n + over_admit] if over_admit else [])}
    if resize and not need <= set(sizes):
        fb.event("graph_resize", name=name, fit=fit_n, captured=sorted(set(sizes)), need=sorted(need))
        fb.stop_server()
        summary["resize"] = sorted(need)
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        return summary
    fb.smoke(BASE, d / "smoke.json")
    plan = [(n, eq, EQ_GEN, None) for n in eq_lanes] + ([(fit_n, fb.DEPTH, fb.GEN, None)] if fit else [])
    plan += [(fit_n + over_admit, fb.DEPTH, fb.GEN, over_seconds)] if over_admit else []
    sampler = fb.vllm_metrics.Sampler(BASE, d / "metrics.jsonl")
    sampler.start()
    gpu = fb.GpuSampler(d / "gpu.csv")
    gpu.start()
    levels = {}
    for streams, depth, gen, cap in plan:
        if fb.left() < (cap or level_seconds(streams, depth)) + 600:
            fb.event("skip_level", name=name, streams=streams, depth=depth, left=round(fb.left()))
            continue
        if fb.SERVER.get("p") is None or fb.SERVER["p"].poll() is not None:
            fb.event("server_died", name=name, before_level=streams, tail=fb.tail(d / "server.log"))
            summary["server_died_before"] = streams
            break
        if not fb.drain(BASE):
            fb.event("drain_timeout", name=name, streams=streams)
            break
        prompts = build_prompts(max(48, streams + 16), depth)
        levels.update(run_level(d, sampler, prompts, streams, depth, gen, cap))
        summary["levels"] = levels
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        time.sleep(20)
    summary["host_end"] = host_facts(d, "end")
    sampler.stop()
    gpu.stop()
    summary["server_alive_at_end"] = fb.SERVER.get("p") is not None and fb.SERVER["p"].poll() is None
    fb.stop_server()
    summary["levels"] = levels
    summary["log_health"] = log_health(d / "server.log")
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.mark(name, ok=any((v.get("window") or {}).get("gen_tok_s") for v in levels.values()))
    return summary


def fit_ok(summary: dict) -> bool:
    return any(v.get("depth") == fb.DEPTH and (v.get("window") or {}).get("gen_tok_s")
               for v in (summary.get("levels") or {}).values())


def lanes_dp2_eq(m: str) -> dict:
    """DP2 mode m, boot A: the equal-lane levels with small graphs; gives the pool."""
    name = f"lanes_dp2_{m}"
    if fb.done(name) and (fb.OUT / name / "summary.json").exists():
        return json.loads((fb.OUT / name / "summary.json").read_text())
    sizes = SMALL_GRAPHS + [n // 2 for n in EQ_LANES] + [-(-n // 2) for n in EQ_LANES]
    return phase_lanes(name, f"dp2_{m}", sizes, EQ_LANES, fit=False)


def projected_fit_tok(m: str):
    """Aggregate tok/s a mode would reach at its fit if its per-lane rate at the most equal lanes held: picks the
    mode whose fit gets measured (the bigger pool can win over a slightly slower step)."""
    try:
        a = json.loads((fb.OUT / f"lanes_dp2_{m}" / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    tok = eq_tok(f"lanes_dp2_{m}", max(EQ_LANES))
    if not tok or not a.get("pool"):
        return None
    return tok / max(EQ_LANES) * fit_of(a["pool"], int(os.environ.get("FNX_LANES_MAX", "64")))


def lanes_dp2_fit(m: str, pool=None):
    """Boot B: the resident fit at 59k + 8k with graphs at exactly the per-engine lane counts, sized from `pool`
    (default: boot A's). If the engine dies, one retry at util 0.94."""
    name, label = f"lanes_dp2_{m}", f"dp2_{m}"
    if pool is None:
        pool = json.loads((fb.OUT / name / "summary.json").read_text())["pool"]
    if not pool:
        fb.event("skip_fit", name=name, reason="no pool to size the graphs from")
        return
    max_lanes = int(os.environ.get("FNX_LANES_MAX", "64"))
    sizes = SMALL_GRAPHS + fit_sizes(fit_of(pool, max_lanes), 2)
    for suffix, util in (("_fit", LANES_UTIL), ("_fit94", 0.94)):
        if fb.done(name + suffix) and (fb.OUT / (name + suffix) / "summary.json").exists():
            b = json.loads((fb.OUT / (name + suffix) / "summary.json").read_text())
        elif fb.left() < 2400:
            fb.event("skip_budget", phase=name + suffix, left=round(fb.left()))
            return
        else:
            b = phase_lanes(name + suffix, label, sizes, [], fit=True, util=util)
        died = (not b.get("server_ready_seconds") or b.get("server_died_before")
                or b.get("server_alive_at_end") is False)
        if fit_ok(b) or not died:
            return
        fb.event("fit_retry", name=name, after=suffix, reason="engine died before the fit level finished")


def probe_pool(m: str) -> int:
    """64k-only plan: a DP2 boot with no levels (small graphs), only to read the pool at chunk FNX_DP2_BATCH and size
    the fit boots' graphs exactly. The modes' pools differ by ~0.2 GiB/GPU (sp replicates the shared expert), so one
    probe sizes both (+-2 lanes per engine)."""
    name = "lanes_dp2_probe"
    if fb.done(name) and (fb.OUT / name / "summary.json").exists():
        return json.loads((fb.OUT / name / "summary.json").read_text()).get("pool") or 0
    s = phase_lanes(name, f"dp2_{m}", SMALL_GRAPHS, [], fit=False)
    fb.mark(name, ok=bool(s.get("pool")))
    return s.get("pool") or 0


def lanes_dp2_best_fit(ms):
    """The fit for the DP2 mode with the highest projected aggregate at its fit (FNX_DP2_FIT_ALL=1: every mode)."""
    proj = {m: projected_fit_tok(m) for m in ms}
    fb.event("dp2_projection", **{m: round(v, 1) if v else None for m, v in proj.items()})
    ranked = [m for m in sorted(proj, key=lambda m: -(proj[m] or 0)) if proj[m]]
    for m in ranked if os.environ.get("FNX_DP2_FIT_ALL") == "1" else ranked[:1]:
        lanes_dp2_fit(m)


def lanes_tp4(eq_lanes, fit: bool):
    """TP4 at its production chunk (8192). Graph sizes from FNX_DP2_TP4_POOL (the pool measured at util 0.96 on an
    earlier box) when given, else the replay prediction, else the stock list."""
    max_lanes = int(os.environ.get("FNX_LANES_MAX", "64"))
    sizes = set(SMALL_GRAPHS) | set(eq_lanes)
    if fit:
        hint = os.environ.get("FNX_DP2_TP4_POOL")
        if hint:
            sizes |= set(fit_sizes(fit_of(int(hint), max_lanes), 1))
        else:
            sizes |= set(predicted_sizes("tf_tp4", 1, max_lanes)) or set(graphs(max_lanes))
    phase_lanes("lanes_tp4" if fit else "lanes_tp4cal", "tp4", sorted(sizes), eq_lanes, fit=fit)


EXPERT_SLOT_GIB = 58.4 / 512 / 4  # one routed expert per layer stack, on one of the 4 EP ranks (W4A16 checkpoint)


def verify_keep(name: str, keep: int, mask: str, uneven: bool, pool_hint, over_admit: int = 0):
    """DP2 dp at keep's 64k fit with the indexer cap (EXTRA_ENV) and the diagnostics (FNX_DP2_DIAG=1). Graph sizes:
    from pool_hint (a measured pool of this exact config), else predicted from v_k384_dp's measured pool and KV GiB
    plus the expert weights keep frees per GPU. A miss reboots once with exact sizes."""
    if keep != KEEP or mask != MASK:
        for n in (PRUNED, QUANT):  # disk: one pruned copy at a time next to the 125 GB source
            shutil.rmtree(fb.MODELS / n, ignore_errors=True)
        set_keep(keep, mask, uneven)
    if not (fb.done(prep_marker()) and (fb.MODELS / QUANT / "REQUANT_RECEIPT.json").exists()):
        phase_prep()
    if uneven:
        EXTRA_ENV["ARC2_FNX_PER_LAYER_EXPERTS"] = "1"
    max_lanes = int(os.environ.get("FNX_LANES_MAX", "64"))
    band = (-2, -1, 0, 1, 2)
    if not pool_hint:
        ref = json.loads((fb.OUT / "v_k384_dp" / "summary.json").read_text())
        kv = float(sorted(ref.get("kv_gib") or ["0"])[0])
        pool_hint = int(ref["pool"] * (kv + (384 - keep) * EXPERT_SLOT_GIB) / kv) if kv and ref.get("pool") else 0
        band = (-3, -2, -1, 0, 1, 2, 3)
        fb.event("predicted_fit", name=name, pool=pool_hint, fit=fit_of(pool_hint, max_lanes))
    per = -(-fit_of(pool_hint, max_lanes) // 2) if pool_hint else 16
    sizes = SMALL_GRAPHS + sorted({max(1, per + k) for k in band} | {-(-(fit_of(pool_hint, max_lanes) + over_admit) // 2)})
    s = phase_lanes(name, "dp2_dp", sizes, [], fit=True, over_admit=over_admit, resize=True)
    if s.get("resize"):
        exact = SMALL_GRAPHS + sorted(set(s["resize"]) | {max(1, x + k) for x in s["resize"] for k in (-1, 1)})
        phase_lanes(name + "_r", "dp2_dp", exact, [], fit=True, over_admit=over_admit)
    fb.mark(name, ok=True)


# ---------------------------------------------------------------- INT3 expert overlay (FNX_DP2_PLAN=int3)
GIB = 2**30


def nvrtc_env() -> dict:
    """humming JIT-compiles with NVRTC from the venv's nvidia wheels (nvidia-cuda-nvrtc), and libnvrtc dlopens
    libnvrtc-builtins by name, so its directory must be on LD_LIBRARY_PATH. Without it every INT3 worker dies with
    'failed to open libnvrtc-builtins.so.13.0' (arc2fnx-dp2i3-k340-1020a and -1020b).
    Searches fb.VENV itself. Son's fnx_int3.py version (75148ab) took Path(fb.PY).resolve().parents[1]: resolve()
    follows the venv's bin/python symlink to the base interpreter, so it globbed /usr and found nothing (1020b:
    nvrtc_lib_dirs []). Then a dlopen preflight in the venv with that path, so a miss costs seconds, not a boot."""
    dirs = sorted({str(p.parent) for p in Path(fb.VENV).glob("lib/python3*/site-packages/nvidia/**/libnvrtc-builtins.so*")})
    if not dirs:  # any other layout of the wheel
        dirs = sorted({str(p.parent) for p in Path(fb.VENV).rglob("libnvrtc-builtins.so*")})
    env = {}
    if dirs:
        env["LD_LIBRARY_PATH"] = ":".join(dirs + [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p])
    code = ("import ctypes, glob, os\n"
            "names = sorted({os.path.basename(p) for d in os.environ.get('LD_LIBRARY_PATH', '').split(':') if d\n"
            "                for p in glob.glob(os.path.join(d, 'libnvrtc-builtins.so*'))}) or ['libnvrtc-builtins.so.13.0']\n"
            "ok = []\n"
            "for n in names:\n"
            "    try:\n"
            "        ctypes.CDLL(n); ok.append(n)\n"
            "    except OSError as e:\n"
            "        print('DLOPEN_FAIL', n, e)\n"
            "print('DLOPEN_OK' if ok else 'DLOPEN_NONE', ok)\n")
    log = fb.OUT / "prep" / "nvrtc_preflight.log"
    fb.run([fb.PY, "-c", code], log=log, env={**fb.ENV_BASE, **env}, check=False, timeout=120)
    ok = "DLOPEN_OK" in log.read_text(errors="replace") if log.exists() else False
    fb.event("nvrtc_lib_dirs", dirs=dirs, dlopen_ok=ok)
    env["_NVRTC_OK"] = "1" if ok else "0"
    return env


def free_hybrid() -> None:
    """Copied from jobs/fnx_int3/fnx_int3.py (Son's): the pruned dirs no longer need the hybrid's expert shards, so
    delete every hybrid .safetensors no other model dir links to (the INT3 overlay writes ~20 GB)."""
    linked = set()
    for d in fb.MODELS.iterdir():
        if d.is_dir() and d.name != "hybrid":
            linked.update(f.resolve() for f in d.iterdir() if f.is_symlink())
    freed = 0
    for f in sorted((fb.MODELS / "hybrid").glob("*.safetensors")):
        if f.resolve() not in linked:
            freed += f.stat().st_size
            f.unlink()
    fb.event("free_hybrid", freed_gb=round(freed / 1e9, 1), free_gb=round(shutil.disk_usage(fb.TMP).free / 1e9, 1))


def int3_overlay(src: str, layers: str) -> tuple[str | None, dict]:
    """arc2vllm/requant_experts.py (Son's) on the box GPU: `layers`' routed experts INT4 -> INT3 g128 with
    MSE-clipped scales. Stock vLLM 0.30 then serves those MoE layers through humming, the rest through Marlin."""
    out = f"{src}_e3"
    d = fb.OUT / "prep"
    d.mkdir(parents=True, exist_ok=True)
    rec = fb.MODELS / out / "REQUANT_EXPERTS_RECEIPT.json"
    if not rec.exists():
        shutil.rmtree(fb.MODELS / out, ignore_errors=True)
        t = time.time()
        rc = fb.run([fb.PY, fb.JOB / "requant_experts.py", fb.MODELS / src, fb.MODELS / out, "--layers", layers,
                     "--clip", "--device", "cuda"], log=d / f"requant_experts_{out}.log", check=False, timeout=5400)
        fb.event("requant_experts", out=out, layers=layers, rc=rc, seconds=round(time.time() - t))
    if not rec.exists():
        return None, {}
    shutil.copy2(rec, d / f"REQUANT_EXPERTS_RECEIPT_{out}.json")
    r = json.loads(rec.read_text())
    keep = {k: r.get(k) for k in ("layers", "saved_gb", "rel_err_vs_int4_median", "rel_err_vs_int4_max", "seconds")}
    fb.event("int3_receipt", **keep, free_gb=round(shutil.disk_usage(fb.TMP).free / 1e9, 1))
    return out, r


def dp2_fit_arm(name: str, model: str, pool_hint: int, band=(-3, -2, -1, 0, 1, 2, 3), env=None) -> dict:
    """DP2 dp at the 64k fit for `model`, graphs sized from pool_hint; one reboot with exact sizes on a miss."""
    max_lanes = int(os.environ.get("FNX_LANES_MAX", "64"))
    per = -(-fit_of(pool_hint, max_lanes) // 2)
    fb.event("predicted_fit", name=name, pool=pool_hint, fit=fit_of(pool_hint, max_lanes), per_engine=per)
    sizes = SMALL_GRAPHS + sorted({max(1, per + k) for k in band})
    s = phase_lanes(name, "dp2_dp", sizes, [], fit=True, resize=True, model=model, env_extra=env)
    if s.get("resize"):
        exact = SMALL_GRAPHS + sorted(set(s["resize"]) | {max(1, x + k) for x in s["resize"] for k in (-1, 1)})
        s = phase_lanes(name + "_r", "dp2_dp", exact, [], fit=True, model=model, env_extra=env)
    fb.mark(name, ok=fit_ok(s))
    return s


NVRTC = {"ok": None, "env": {}}  # the dlopen preflight's verdict (None: not run) and the INT3 server's extra env


def int3_arm(name: str, model_fn, hint_fn) -> None:
    """The INT3 arm, unless the NVRTC preflight already shows humming's JIT can't load its builtins."""
    if NVRTC["ok"] is False:
        fb.event("skip_int3", reason="libnvrtc-builtins does not dlopen with the venv's dirs on LD_LIBRARY_PATH")
        fb.mark(name, ok=False, reason="nvrtc preflight")
        return
    dp2_fit_arm(name, model_fn(), hint_fn(), env=NVRTC["env"])


def int3_result() -> bool:
    """Did the INT3 arm (or its exact-graph reboot) measure a fit level?"""
    for n in ("v_i3_dp2_int3", "v_i3_dp2_int3_r"):
        f = fb.OUT / n / "summary.json"
        if f.exists() and fit_ok(json.loads(f.read_text())):
            return True
    return False


def int4_if_int3(hint_i4: int, int3_planned: bool) -> None:
    """The INT4 arm runs whatever the INT3 arm did: its tok/s on the BF16 indexer is a number of its own (Jack's
    start-here page). The INT3 arm is never retried on the same box; its outcome is only logged here."""
    if int3_planned:
        fb.event("int3_status", result=int3_result())
    dp2_fit_arm("v_i3_dp2_int4", QUANT, hint_i4)


def int3_plan(plan: list) -> None:
    """keep-340 tau (uneven), INT4 dense + K4V4 KV + BF16 indexer, DP2 dp: the INT3 overlay arm and the INT4 arm on
    one box. Graphs: INT4 from FNX_DP2_POOL_HINT_I4 (measured 2,539,962 on this stack), INT3 = that x (KV GiB + the
    overlay's saved bytes per GPU) / KV GiB."""
    EXTRA_ENV.update(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=os.environ.get("FNX_DP2_INDEXER_MB", "128"),
                     ARC2_FNX_PER_LAYER_EXPERTS="1", HUMMING_CACHE_DIR=str(fb.TMP / "cache/humming"))
    layers = os.environ.get("FNX_DP2_INT3_LAYERS", "6-23,40-43")
    # measured on arc2fnx-dp2i3-k340-1020a (INT4 arm, BF16 indexer): pool 2,539,962 (fit 34), 5.46 GiB KV per GPU
    hint_i4 = int(os.environ.get("FNX_DP2_POOL_HINT_I4", "2539962"))
    kv_i4 = float(os.environ.get("FNX_DP2_KV_GIB_I4", "5.46"))

    def prep():
        if KEEP != 340 or MASK != "keep340_tau.json":
            set_keep(340, "keep340_tau.json", True)
        if not (fb.done(prep_marker()) and (fb.MODELS / QUANT / "REQUANT_RECEIPT.json").exists()):
            phase_prep()
        free_hybrid()
        nv = nvrtc_env()
        NVRTC["ok"] = nv.pop("_NVRTC_OK") == "1"
        NVRTC["env"] = nv  # the INT3 server's env only (humming's JIT); the INT4 arm runs as measured before
        out, rec = int3_overlay(QUANT, layers)
        fb.mark("int3_prep", ok=bool(out), model=out, saved_gb=rec.get("saved_gb"))

    def int3_hint() -> int:
        try:
            saved = float(json.loads((fb.OUT / "phases" / "int3_prep.done").read_text()).get("saved_gb") or 4.9)
        except (OSError, ValueError):
            saved = 4.9
        return int(hint_i4 * (kv_i4 + saved * 1e9 / 4 / GIB) / kv_i4)

    plan.append(("int3_prep_step", prep, 1500))  # always runs: a resumed VM has an empty /tmp (receipts gate the work)
    arms = [a for a in os.environ.get("FNX_DP2_INT3_ARMS", "int3,int4").split(",") if a]
    for arm in arms:
        if arm == "int3":
            plan.append(("v_i3_dp2_int3", lambda: int3_arm("v_i3_dp2_int3", lambda: f"{QUANT}_e3", int3_hint), 3300))
        elif arm == "int4":
            plan.append(("v_i3_dp2_int4", lambda: int4_if_int3(hint_i4, "int3" in arms), 2700))


def eq_tok(name: str, streams: int):
    try:
        lv = json.loads((fb.OUT / name / "summary.json").read_text()).get("levels") or {}
    except (OSError, ValueError):
        return None
    return next((v["window"].get("gen_tok_s") for v in lv.values()
                 if v.get("streams") == streams and v.get("depth") != fb.DEPTH), None)


# ---------------------------------------------------------------- main
def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_dp2", keep=KEEP, mask=MASK, modes=modes(), dp2_batch=DP2_BATCH,
             engram=os.environ.get("FNX_DP2_ENGRAM", "replica"), replay=os.environ.get("FNX_DP2_REPLAY", "1"),
             tp4=os.environ.get("FNX_DP2_TP4_LANES", "1"))
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        phase_entry()
        if os.environ.get("FNX_DP2_PLAN") not in ("verify", "int3") and not (
                fb.done(prep_marker()) and (fb.MODELS / QUANT / "REQUANT_RECEIPT.json").exists()):
            phase_prep()  # the verify plan preps each model itself
        plan = []
        if os.environ.get("FNX_DP2_REPLAY", "1") == "1":
            plan.append(("tf_tp4", lambda: phase_replay("tf_tp4", "tp4", "ref"), 1500))
            plan += [(f"tf_dp2_{m}", (lambda m=m: phase_replay(f"tf_dp2_{m}", f"dp2_{m}", "cmp")), 1500)
                     for m in modes()]
        ms = modes()
        tp4 = os.environ.get("FNX_DP2_TP4_LANES", "1")  # 1: fit + equal lanes | cal: 24 lanes only | 0: none
        if os.environ.get("FNX_DP2_PLAN") == "int3":  # keep-340 tau, INT3 expert overlay vs INT4, BF16 indexer
            int3_plan(plan)
            tp4 = "0"
        elif os.environ.get("FNX_DP2_PLAN") == "verify":  # the re-prefill OOM fix, then keep-340 uneven at its fit
            EXTRA_ENV["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = os.environ.get("FNX_DP2_INDEXER_MB", "128")
            if os.environ.get("FNX_DP2_VERIFY_384", "1") == "1":
                plan.append(("v_k384_dp", lambda: verify_keep("v_k384_dp", 384, "keep384_speedonly.json", False,
                                                              int(os.environ.get("FNX_DP2_POOL_HINT", "2396492")),
                                                              over_admit=4), 2700))
            if os.environ.get("FNX_DP2_VERIFY_340", "1") == "1":
                hint340 = int(os.environ.get("FNX_DP2_POOL_HINT_340", "0")) or None  # measured pool: exact graphs
                plan.append(("v_k340_dp", lambda: verify_keep("v_k340_dp", 340, "keep340_tau.json", True, hint340),
                             2900))
            tp4 = "0"
        elif os.environ.get("FNX_DP2_PLAN") == "fit64":  # 64k cap only: probe the pool, then every mode's fit
            plan.append(("lanes_dp2_probe", lambda: probe_pool(ms[0]), 1200))
            plan += [(f"lanes_dp2_{m}_fitstep", (lambda m=m: lanes_dp2_fit(m, probe_pool(ms[0]))), 2400) for m in ms]
        else:
            plan += [(f"lanes_dp2_{m}", (lambda m=m: lanes_dp2_eq(m)), 1800) for m in ms]
            plan.append(("lanes_dp2_fit", lambda: lanes_dp2_best_fit(ms), 2400))
        if tp4 == "1":
            raw = os.environ.get("FNX_DP2_TP4_EQ_LANES", ",".join(map(str, EQ_LANES)))  # "none": fit only
            tp4_eq = [int(x) for x in raw.split(",") if x.strip().isdigit()]
            plan.append(("lanes_tp4", lambda: lanes_tp4(tp4_eq, True), 2100))
        elif tp4 == "cal":  # cross-box calibration of a DP2-only run against a TP4 run on another box
            plan.append(("lanes_tp4cal", lambda: lanes_tp4([max(EQ_LANES)], False), 1200))
        gate = os.environ.get("FNX_DP2_GATE", "1") == "1"
        for name, fn, need in plan:
            if fb.done(name) and not name.endswith(("_fit", "_fitstep", "_step")):  # these resume their own sub-phases
                fb.event("skip_done", phase=name)
                continue
            if name.startswith("lanes_dp2_") and name.split("_")[2] in modes() and gate:
                v = drift_verdict(name.split("_")[2])
                fb.event("drift_verdict", phase=name, **{k: v[k] for k in ("ran", "gross", "ratio_mean") if k in v})
                if v.get("gross"):
                    fb.event("skip_gate", phase=name, reason="replay drift far above the TP4 noise floor")
                    fb.mark(name, ok=False, reason="drift gate")
                    continue
            if fb.left() < need:
                fb.event("skip_budget", phase=name, left=round(fb.left()))
                continue
            t = time.time()
            fb.event("phase_start", phase=name)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - one failed config must not stop the next one
                fb.event("phase_error", phase=name, error=repr(exc)[:500])
                fb.stop_server()
            fb.event("phase_end", phase=name, seconds=round(time.time() - t))
        verdicts = {m: drift_verdict(m) for m in modes()}
        (fb.OUT / "drift_verdicts.json").write_text(json.dumps(verdicts, indent=1) + "\n")
        fb.event("drift_verdicts", **{m: {k: v.get(k) for k in ("ran", "gross", "ratio_mean")}
                                      for m, v in verdicts.items()})
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
