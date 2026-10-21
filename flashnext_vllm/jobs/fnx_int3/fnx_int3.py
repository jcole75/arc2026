#!/usr/bin/env python3
"""Int3 experts box: Flash-Next keep-340 (per-layer tau mask) at the 64k cap, INT4 experts vs an INT3 overlay.

Stock vLLM 0.30 serves 3-bit auto-round MoE layers through humming-kernels (HummingMoEMethod) and 4-bit ones through
Marlin; arc2vllm/requant_experts.py writes the overlay (int4 -> int3 g128, MSE-clipped scales) and its extra_config.
Freed expert bytes become KV pool, so the question is lanes and tok/s at the cap on the same stack.

Phases: env, dl, kernel check (INT4 KV kernels), prune keep340_tau, requant dense to INT4 (+ HC up), requant the
FNX_INT3_LAYERS experts to INT3, then the arms in FNX_INT3_ARMS order while the budget lasts:
  tp4_int4    TP4 + EP, INT4 experts: the baseline on this exact stack
  tp4_int3    TP4 + EP, INT3 overlay
  tp4_int3all TP4 + EP, every layer INT3 (only if listed)
Every arm: INT4 dense + quantized HC, K4V4 QSA KV with the BF16 indexer cache (FP8 indexer + K4V4 corrupts mixed
prefill steps), per-layer expert counts, the 128 MB indexer logits cap (fnx_boot default), util 0.94 with 4096-token
prefill chunks, max_num_seqs 64, lanes
auto-fit at FNX_INT3_DEPTH-token prompts + FNX_INT3_GEN generated tokens (default 55k + 12k: the same ~69k-token lane
as 59k + 8k, with a longer all-resident window at ~24 lanes). humming JIT-compiles its kernels on the first forward;
HUMMING_CACHE_DIR keeps them across arms.
Env: FNX_INT3_LAYERS (6-23,40-43), FNX_INT3_ARMS (tp4_int4,tp4_int3), FNX_INT3_DEPTH, FNX_INT3_GEN, FNX_INT3_MAX (64).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import fnx_boot as fb
import fnx_lanes as fl

KEEP, MASK = 340, "keep340_tau.json"
PRUNED = "lanes_keep340_tau"
LAYERS = os.environ.get("FNX_INT3_LAYERS", "6-23,40-43")
ARMS = [a for a in os.environ.get("FNX_INT3_ARMS", "tp4_int4,tp4_int3").split(",") if a]
MAX_SEQS = int(os.environ.get("FNX_INT3_MAX", "64"))
fb.DEPTH = int(os.environ.get("FNX_INT3_DEPTH", "55000"))
fb.GEN = int(os.environ.get("FNX_INT3_GEN", "12000"))
SERVE_ENV = {"ARC2_FNX_QSA_FP8KV": "1", "ARC2_FNX_QUANT_HC": "1", "ARC2_FNX_PER_LAYER_EXPERTS": "1", **fl.DIAG,
             "HUMMING_CACHE_DIR": str(fb.TMP / "cache/humming")}
# the measured best no-MTP footing (mtpsweep v0u94: 4096-token chunks + util 0.94 gave keep-384 a 1.41M pool, 19
# lanes, 392.7 tok/s, vs 1.19M / 16 / 364.8 at 8192 + 0.96)
UTIL, BATCHED = 0.94, 4096


def nvrtc_env() -> dict:
    """humming JIT-compiles with NVRTC from the venv's nvidia wheels; libnvrtc dlopens libnvrtc-builtins by name, so
    its directory must be on LD_LIBRARY_PATH (without it every worker dies: 'failed to open
    libnvrtc-builtins.so.13.0', arc2fnx-dp2i3-k340-1020a). Searches fb.VENV itself: resolving fb.PY follows the
    venv's bin/python symlink to the base interpreter and finds nothing (arc2fnx-dp2i3-k340-1020b: dirs [])."""
    venv = Path(fb.VENV)
    dirs = sorted({str(p.parent) for p in venv.glob("lib/python3*/site-packages/nvidia/**/libnvrtc-builtins.so*")})
    if not dirs:
        dirs = sorted({str(p.parent) for p in venv.rglob("libnvrtc-builtins.so*")})
    fb.event("nvrtc_lib_dirs", dirs=dirs)
    if not dirs:
        return {}
    return {"LD_LIBRARY_PATH": ":".join(dirs + [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p])}


def free_hybrid() -> None:
    """The keep-340 dirs no longer need the hybrid's expert shards (prune rewrote them): delete every hybrid
    .safetensors no other model dir links to, so the INT3 overlay fits on the box disk (~21 GB free otherwise)."""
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


def prune() -> str | None:
    d = fb.OUT / "prep"
    d.mkdir(parents=True, exist_ok=True)
    if not (fb.MODELS / PRUNED / "PRUNE_RECEIPT.json").exists():
        shutil.rmtree(fb.MODELS / PRUNED, ignore_errors=True)
        t = time.time()
        rc = fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / MASK, fb.MODELS / PRUNED,
                     "--allow-uneven"], log=d / "prune.log", check=False)  # tau masks keep a different count per layer
        fb.event("prune", keep=KEEP, mask=MASK, rc=rc, seconds=round(time.time() - t))
    return PRUNED if (fb.MODELS / PRUNED / "PRUNE_RECEIPT.json").exists() else None


def int3(src: str, layers: str, tag: str) -> str | None:
    """INT3 overlay of `src` (a dense-requantized dir) for `layers`; returns the dir name or None."""
    out = f"{src}_e3{tag}"
    d = fb.OUT / "prep"
    if not (fb.MODELS / out / "REQUANT_EXPERTS_RECEIPT.json").exists():
        shutil.rmtree(fb.MODELS / out, ignore_errors=True)
        t = time.time()
        rc = fb.run([fb.PY, fb.JOB / "requant_experts.py", fb.MODELS / src, fb.MODELS / out, "--layers", layers,
                     "--clip", "--device", "cuda"], log=d / f"requant_experts_{out}.log", check=False, timeout=5400)
        fb.event("requant_experts", out=out, layers=layers, rc=rc, seconds=round(time.time() - t))
    rec = fb.MODELS / out / "REQUANT_EXPERTS_RECEIPT.json"
    if not rec.exists():
        return None
    shutil.copy2(rec, d / f"REQUANT_EXPERTS_RECEIPT_{out}.json")
    r = json.loads(rec.read_text())
    fb.event("int3_overlay", out=out, layers=r.get("layers"), saved_gb=r.get("saved_gb"),
             rel_err_median=r.get("rel_err_vs_int4_median"), rel_err_max=r.get("rel_err_vs_int4_max"))
    return out


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_int3", layers=LAYERS, arms=ARMS, depth=fb.DEPTH, gen=fb.GEN)
    results = {}
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        if not fl.kernel_check():
            fb.event("speed_error", error="INT4 KV kernel check failed")
            return
        pruned = prune()
        q4 = fl.requant(KEEP, pruned, hc=True) if pruned else None
        if q4 is None:
            fb.event("speed_error", error="prune or dense requant failed")
            return
        free_hybrid()
        SERVE_ENV.update(nvrtc_env())
        models = {"tp4_int4": q4}
        for arm in ARMS:
            if arm == "tp4_int3":
                models[arm] = int3(q4, LAYERS, "")
            elif arm == "tp4_int3all":
                models[arm] = int3(q4, "all", "all")
        for arm in ARMS:
            model = models.get(arm)
            if model is None:
                fb.event("speed_error", variant=arm, error="no model")
                continue
            name = f"int3_k{KEEP}_{arm}"
            t = time.time()
            try:
                if not (fb.done(name) and (fb.OUT / name / "summary.json").exists()):
                    fb.phase_fnx(name, MASK, "auto_fit", MAX_SEQS, BATCHED, UTIL, fl.graphs(MAX_SEQS), model=model,
                                 kv="int4_per_token_head", env_extra=SERVE_ENV, extra_args=[], dp=1)
            except Exception as exc:  # noqa: BLE001 - one broken arm must not stop the next
                fb.event("phase_error", phase=name, error=repr(exc)[:500])
                fb.stop_server()
            summ = fb.OUT / name / "summary.json"
            sj = json.loads(summ.read_text()) if summ.exists() else {}
            n = sj.get("resident_fit")
            lv = (sj.get("levels") or {}).get(f"s{n}", {}) if n else {}
            tok_s = (lv.get("window") or {}).get("gen_tok_s")
            results[arm] = {"model": model, "kv_tokens": sj.get("kv_tokens"), "lanes": n, "gen_tok_s": tok_s,
                            "window_s": (lv.get("window") or {}).get("seconds"), "seconds": round(time.time() - t)}
            base = (results.get("tp4_int4") or {}).get("gen_tok_s")
            fb.event("int3_arm", arm=arm, lanes=n, gen_tok_s=tok_s, kv_tokens=(sj.get("kv_tokens") or [None])[:1],
                     vs_int4=round(tok_s / base - 1, 4) if tok_s and base else None)
            (fb.OUT / "int3_summary.json").write_text(json.dumps(
                {"keep": KEEP, "mask": MASK, "layers": LAYERS, "depth": fb.DEPTH, "gen": fb.GEN, "arms": results},
                indent=1) + "\n")
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
