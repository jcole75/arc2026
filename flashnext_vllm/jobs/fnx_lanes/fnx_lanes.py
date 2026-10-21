#!/usr/bin/env python3
"""Stuff the lanes: Flash-Next decode tok/s at the most resident lanes, across prune depths (4x L4).

For each prune level (keep-104, keep-384, keep-256; speed-only / Jack-ranked masks, accuracy not measured):
prune the W4A16 hybrid, requantize the dense projections (GDN, QSA, HC up) to INT4, and serve with every
lane lever: INT4 (K4V4) QSA KV, FP8 indexer cache, util 0.96, up to 64 lanes with CUDA graphs to 64. Levels are
sized from the reported KV pool: the resident fit, then half of it (59k-depth prompts, 8k generations).
Every config is probed first (boot + smoke, load diagnostics on), then the most-lanes config that came up is
measured (the next one if its measurement fails), so every prune level yields a number:
  full (INT4 dense + HC + K4V4) -> no_hc (INT4 dense + K4V4) -> kv4 (BF16 dense +
  K4V4) -> kv8 (INT4 dense + FP8 KV) -> base (BF16 dense, FP8 KV) -> bf16kv (stock vLLM)
The FP8 + INT4 QSA kernel check runs once before the first server. Reuses fnx_boot.py helpers.
Env: FNX_LANES_KEEPS (default "104,384,256"), FNX_LANES_MAX (default 64), FNX_LANES_PROBE (default 1).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

import fnx_boot as fb

MASKS = {100: "keep100_speedonly.json", 104: "keep104_speedonly.json", 152: "keep152_speed.json",
         200: "keep200_speed.json", 256: "keep256_arc2.json", 340: "keep340_speed.json", 384: "keep384_speedonly.json"}
DENSE = "gdn,qsa,hc_up"  # lm_head: stock Qwen4Exp builds it unquantized
DENSE_NO_HC = "gdn,qsa"
CHAIN = [  # (label, int4 dense, quantized HC, kv dtype), most resident lanes first
    ("full", True, True, "int4_per_token_head"),
    ("no_hc", True, False, "int4_per_token_head"),
    ("kv4", False, False, "int4_per_token_head"),
    ("kv8", True, True, "fp8_e4m3"),
    ("base", False, False, "fp8_e4m3"),
    ("bf16kv", False, False, "bfloat16"),  # stock: always comes up
]
# DP4 configs are out of the chain: vLLM's Qwen4Exp ignores engram dp_shared_memory, so every DP engine pins its own
# 47.7 GB PLE table (4 x 47.7 GB > 188 GB host RAM). DP2 x TP2 is measured by jobs/fnx_dp2.
DP = {"full_dp4_lm8": 4, "full_dp4": 4, "kv8_dp4": 4}
LM8 = {"full_dp4_lm8"}  # lm_head requantized to INT8 (W8A16) and loaded through ARC2_FNX_QUANT_LM_HEAD  # data-parallel engines per config (the rest are TP4)
PROVEN = {"base", "bf16kv"}  # came up and measured on the 19-Oct boxes: not probed again
DIAG = {"ARC2_FNX_LOAD_DIAG": "1"}  # names the layer + tensor if a requantized checkpoint does not load


def topk_view(model: str, k: int) -> str:
    """A view of `model` whose config routes k experts per token (files symlinked, config.json rewritten)."""
    src, name = fb.MODELS / model, f"{model}_top{k}"
    dst = fb.MODELS / name
    if not (dst / "config.json").exists():
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.name != "config.json" and not (dst / f.name).exists():
                try:
                    (dst / f.name).symlink_to(f.resolve())
                except OSError:  # no symlink privilege (local tests)
                    shutil.copy2(f, dst / f.name)
        cfg = json.loads((src / "config.json").read_text())
        for c in (cfg, cfg.get("text_config") or {}):
            if "num_experts_per_tok" in c:
                c["num_experts_per_tok"] = k
        (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return name


def graphs(max_lanes: int):
    return [g for g in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 96) if g <= max_lanes]


def prepare(keep: int) -> str:
    """Prune to `keep`; returns the pruned dir name."""
    pruned = f"lanes_keep{keep}"
    d = fb.OUT / f"keep{keep}"
    d.mkdir(parents=True, exist_ok=True)
    if not (fb.MODELS / pruned / "PRUNE_RECEIPT.json").exists():
        t = time.time()
        fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / MASKS[keep],
                fb.MODELS / pruned], log=d / "prune.log")
        fb.event("prune", keep=keep, seconds=round(time.time() - t))
    return pruned


def requant(keep: int, pruned: str, hc: bool, lm8: bool = False, bits: int = 4) -> str | None:
    """INT4 (or INT8: bits=8) copy of the dense projections (~35 s). The HC up weights are packed only when the HC
    plugin will load them (a stock HC module cannot read qweight); lm8 adds an INT8 lm_head. Returns the dir name,
    or None if requant failed."""
    quant = (f"lanes_keep{keep}_q{bits}" if hc else f"lanes_keep{keep}_q{bits}nohc") + ("lm8" if lm8 else "")
    d = fb.OUT / f"keep{keep}"
    d.mkdir(parents=True, exist_ok=True)
    if not (fb.MODELS / quant / "REQUANT_RECEIPT.json").exists():
        t = time.time()
        modules = (DENSE if hc else DENSE_NO_HC) + (",lm_head" if lm8 else "")
        rc = fb.run([fb.PY, fb.JOB / "requant_dense.py", fb.MODELS / pruned, fb.MODELS / quant, "--bits", bits,
                     "--modules", modules, "--clip"] + (["--module-bits", "lm_head=8"] if lm8 else []),
                    log=d / f"requant_{quant}.log", check=False, timeout=3600)
        fb.event("requant", keep=keep, hc=hc, lm8=lm8, bits=bits, rc=rc, seconds=round(time.time() - t))
    if not (fb.MODELS / quant / "REQUANT_RECEIPT.json").exists():
        return None
    shutil.copy2(fb.MODELS / quant / "REQUANT_RECEIPT.json", d / f"REQUANT_RECEIPT_{quant}.json")
    return quant


def config_args(keep: int, pruned: str, label: str, q4: bool, hc: bool, kv: str, bits: int = 4):
    model = requant(keep, pruned, hc, lm8=label in LM8, bits=bits) if q4 else pruned
    env = dict(DIAG)
    if label in LM8:
        env["ARC2_FNX_QUANT_LM_HEAD"] = "1"
    if kv != "bfloat16":
        env["ARC2_FNX_QSA_FP8KV"] = "1"
    if hc:
        env["ARC2_FNX_QUANT_HC"] = "1"
    return model, env


def exact_sizes(kv_tokens, dp: int, max_lanes: int) -> list[int]:
    """CUDA-graph sizes for exactly the lane counts the measurement will run (the resident fit and half of it,
    per DP engine too), from the probe's KV pool: no padding up to the next captured size."""
    try:
        pools = [int(str(x).replace(",", "")) for x in kv_tokens or []]
    except ValueError:
        return []
    if not pools:
        return []
    pool = sum(pools[:dp]) if dp > 1 else pools[0]
    fit = max(1, min(max_lanes, int(0.95 * pool / (fb.DEPTH + fb.GEN + 2000))))
    sizes = {fit, max(1, fit // 2)}
    return sorted(sizes | {-(-n // dp) for n in sizes})


def phase_keep(keep: int, int4_ok: bool):
    """Probe every config (boot + smoke, no load), then measure the most-lanes config that came up; if its
    measurement fails, the next probed config is measured."""
    pruned = prepare(keep)
    max_lanes = int(os.environ.get("FNX_LANES_MAX", "64"))
    attn = ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
    probe = os.environ.get("FNX_LANES_PROBE", "1") == "1"
    up = []
    for label, q4, hc, kv in CHAIN:
        if kv == "int4_per_token_head" and not int4_ok:
            fb.event("lanes_probe", keep=keep, config=label, ok=False, reason="int4 kernel check failed")
            continue
        model, env = config_args(keep, pruned, label, q4, hc, kv)
        if model is None:
            fb.event("lanes_probe", keep=keep, config=label, ok=False, reason="requant failed")
            continue
        if not probe or label in PROVEN:
            up.append((label, model, env, kv, []))
            continue
        name = f"keep{keep}_{label}_probe"
        fb.phase_fnx(name, MASKS[keep], [], max_lanes, 8192, 0.96, graphs(max_lanes), model=model, kv=kv,
                     env_extra=env, extra_args=attn, dp=DP.get(label, 1))
        smoke = fb.OUT / name / "smoke.json"
        ok = smoke.exists() and bool(json.loads(smoke.read_text()).get("completion"))
        summ = fb.OUT / name / "summary.json"
        pool = json.loads(summ.read_text()).get("kv_tokens") if summ.exists() else None
        fb.event("lanes_probe", keep=keep, config=label, ok=ok, kv_tokens=pool)
        if ok:
            up.append((label, model, env, kv, exact_sizes(pool, DP.get(label, 1), max_lanes)))
        if fb.left() < 2400:
            break
    for label, model, env, kv, exact in up:
        if fb.left() < 2400:
            fb.event("skip_budget", keep=keep, config=label, left=round(fb.left()))
            return
        name = f"keep{keep}_{label}"
        fb.phase_fnx(name, MASKS[keep], "auto_hi", max_lanes, 8192, 0.96, sorted(set(graphs(max_lanes) + exact)),
                     model=model, kv=kv, env_extra=env, extra_args=attn, dp=DP.get(label, 1))
        summary = fb.OUT / name / "summary.json"
        ok = summary.exists() and any((v.get("window") or {}).get("gen_tok_s")
                                      for v in (json.loads(summary.read_text()).get("levels") or {}).values())
        fb.event("lanes_config", keep=keep, config=label, ok=bool(ok))
        if ok:
            return


def kernel_check() -> bool:
    d = fb.OUT / "kernel_check"
    d.mkdir(parents=True, exist_ok=True)
    fb.fp8_kernel_check(d)
    try:
        summ = json.loads((d / "qsa_fp8_check.json").read_text())["summary"]
        return bool(summ.get("int4_matches_dequant_ref"))
    except Exception:  # noqa: BLE001
        return False


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_lanes")
    keeps = [int(k) for k in os.environ.get("FNX_LANES_KEEPS", "104,384,256").split(",") if k]
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        int4_ok = kernel_check()
        fb.event("int4_kernel_ok", ok=int4_ok)
        prev = None
        for keep in keeps:
            if fb.done(f"keep{keep}"):
                continue
            if fb.left() < 2400:
                fb.event("skip_budget", keep=keep, left=round(fb.left()))
                continue
            if prev is not None:  # disk: one pruned copy at a time next to the 125 GB source
                for n in (f"lanes_keep{prev}", f"lanes_keep{prev}_q4", f"lanes_keep{prev}_q4nohc",
                          f"lanes_keep{prev}_q4lm8"):
                    shutil.rmtree(fb.MODELS / n, ignore_errors=True)
            t = time.time()
            fb.event("phase_start", phase=f"keep{keep}")
            try:
                phase_keep(keep, int4_ok)
            except Exception as exc:  # noqa: BLE001
                fb.event("phase_error", phase=f"keep{keep}", error=repr(exc)[:500])
                fb.stop_server()
            fb.mark(f"keep{keep}")
            fb.event("phase_end", phase=f"keep{keep}", seconds=round(time.time() - t))
            prev = keep
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
