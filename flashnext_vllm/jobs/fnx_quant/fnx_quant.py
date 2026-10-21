#!/usr/bin/env python3
"""'4-bit everything' on Flash-Next keep-384, one 4x L4 box: drift against BF16 dense + FP8 KV, KV pool and tok/s.

Variants (all on the keep-384 speed-only prune of the W4A16 hybrid; experts stay W4A16 everywhere):
  q0_ref        dense BF16, FP8 QSA KV                      -> replay reference (+ batching noise floor)
  q1_int8       dense INT8 (GDN, QSA proj, HC up), FP8 KV
  q2_int4       dense INT4 g128 + clip (HC up g64), FP8 KV
  q3_int4_kv4   dense INT4 + INT4 (K4V4) QSA KV             -> "4-bit everything" on the GPU
  q4_maxlanes   q3 + FP8 indexer cache + util 0.96, up to 64 lanes (graphs to 64)  -> most resident lanes
Each variant: requant (arc2vllm/requant_dense.py on the box GPU) -> serve with the plugins -> replay vs q0_ref
(teacher-forced logprobs over q0's greedy ids, plus greedy divergence) -> decode at 59k depth at the stream counts
given in FNX_QUANT_LEVELS. q3 also runs the FP8 + INT4 kernel check before serving. The masks are speed-only:
nothing here is accuracy; the drift numbers say which variant is worth a dev40 run. Reuses fnx_boot.py.
Env: FNX_QUANT_VARIANTS (comma list, default all), FNX_QUANT_LEVELS ("auto" = 8 streams then the resident
fit from the reported KV pool; or e.g. "12:720,24:900").
"""
from __future__ import annotations

import os
import sys
import time

import fnx_boot as fb

DENSE = "gdn,qsa,hc_up"  # lm_head: stock Qwen4Exp builds it unquantized
VARIANTS = {
    "q0_ref": dict(bits=None, kv="fp8_e4m3", replay="ref"),
    "q1_int8": dict(bits=8, kv="fp8_e4m3", replay="cmp"),
    "q2_int4": dict(bits=4, kv="fp8_e4m3", replay="cmp"),
    "q3_int4_kv4": dict(bits=4, kv="int4_per_token_head", replay="cmp", check=True),
    # every lane lever stacked: 4-bit everything + FP8 indexer cache + util 0.96, up to 64 lanes
    "q4_maxlanes": dict(bits=4, kv="int4_per_token_head", replay="cmp", util=0.96, max_seqs=64, indexer_fp8=True),
}
GRAPHS = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
GRAPHS_64 = GRAPHS + [40, 48, 56, 64]


def levels():
    raw = os.environ.get("FNX_QUANT_LEVELS", "auto")  # auto: 8 streams, then as many as the pool holds
    if raw == "auto":
        return "auto"
    return [(int(n), int(s)) for n, s in (x.split(":") for x in raw.split(","))]


def build_variant(name: str, bits: int | None):
    """keep-384 prune (shared) then, for quantized variants, requant the dense projections into MODELS/<name>."""
    base = fb.MODELS / "q_keep384"
    d = fb.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    if not (base / "PRUNE_RECEIPT.json").exists():
        fb.run([sys.executable, fb.JOB / "prune_experts.py", fb.MODELS / "hybrid", fb.JOB / "keep384_speedonly.json",
                base], log=fb.OUT / "prune.log")
    if bits is None:
        return "q_keep384"
    out = fb.MODELS / name
    if not (out / "REQUANT_RECEIPT.json").exists():
        t = time.time()
        fb.run([fb.PY, fb.JOB / "requant_dense.py", base, out, "--bits", bits, "--modules", DENSE, "--clip"],
               log=d / "requant.log", timeout=3600)
        fb.event("requant", name=name, bits=bits, seconds=round(time.time() - t))
    (d / "REQUANT_RECEIPT.json").write_text((out / "REQUANT_RECEIPT.json").read_text())
    return name


def phase_variant(name: str, spec: dict):
    model = build_variant(name, spec["bits"])
    env = {"ARC2_FNX_QSA_FP8KV": "1"}
    if spec["bits"]:
        env["ARC2_FNX_QUANT_HC"] = "1"
    max_seqs = spec.get("max_seqs", 32)
    extra = ["--attention-config", fb.json.dumps({"indexer_kv_dtype": "fp8"})] if spec.get("indexer_fp8") else []
    fb.phase_fnx(name, "keep384_speedonly.json", levels(), max_seqs, 8192, spec.get("util", 0.94),
                 GRAPHS_64 if max_seqs > 32 else GRAPHS, model=model, kv=spec["kv"], replay_mode=spec["replay"],
                 env_extra=env, pre=fb.fp8_kernel_check if spec.get("check") else None, extra_args=extra)


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_quant")
    wanted = [v for v in os.environ.get("FNX_QUANT_VARIANTS", ",".join(VARIANTS)).split(",") if v]
    phases = [("env", fb.phase_env), ("dl", fb.phase_dl)] + [(v, (lambda v=v: phase_variant(v, VARIANTS[v])))
                                                              for v in wanted]
    try:
        for name, fn in phases:
            if fb.done(name):
                fb.event("skip_done", phase=name)
                continue
            if name not in ("env", "dl") and fb.left() < 1500:
                fb.event("skip_budget", phase=name, left=round(fb.left()))
                continue
            t = time.time()
            fb.event("phase_start", phase=name)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - one failed variant must not stop the others
                fb.event("phase_error", phase=name, error=repr(exc)[:500])
                fb.stop_server()
                if name in ("env", "dl"):
                    raise
            fb.event("phase_end", phase=name, seconds=round(time.time() - t))
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
