#!/usr/bin/env python3
"""Micro-benchmark of the routed-expert paths of router KD (``scripts/router_kd/w4_experts.py``): the per-expert reference loop vs the bulk
path (one vectorised dequant per block of experts + grouped GEMMs), on a random W4 bank.  On CUDA the defaults are the real Flash-Next
shapes (hidden 2560, expert intermediate 640, top-10, 320 kept experts, an 8k-token chunk, bf16); on the CPU small ones (a few seconds).

Per path: a no-grad forward (prefill) and a forward + backward (training window; gradients w.r.t. the hidden states and the routing
weights), median of ``--repeat`` timings after ``--warmup``, as tokens/s, plus the CUDA peak memory; then the bulk-vs-loop differences
(output and both gradients: relative norm, max abs, cosine) and the dequant time per expert (reference ``effective_weight`` loop vs
``expert_stack``).  ``--check`` exits 3 when a relative difference exceeds the tolerance (bf16 2e-2, fp32 1e-5, fp64 1e-10): the GH200
pre-flight gate (``scripts/router_kd/gh200/preflight.sh``).

    python -m scripts.router_kd.bench_experts --device cuda --experts 320 --tokens 8192 --check [--requant int3_humming] [--out B.json]
    python -m scripts.router_kd.bench_experts            # CPU, small sizes
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from scripts.router_kd import w4_experts as w4

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}
TOL = {torch.bfloat16: 2e-2, torch.float32: 1e-5, torch.float64: 1e-10}
PATHS = {"loop": ("loop", None), "bulk": ("bulk", None), "bulk-segments": ("bulk", "segments"), "bulk-grouped": ("bulk", "grouped")}


def random_bank(experts: int, hidden: int, inter: int, *, device, sym: bool = True, seed: int = 0, requant: str | None = None,
                block: int | None = None, gemm: str | None = None) -> w4.W4ExpertBank:
    """Random nibbles (any int32 bits), fp16 scales in [0.002, 0.02] like Intel's checkpoint, sym (no zeros) or random asym zeros."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def proj(k, n):
        q = torch.randint(-2**31, 2**31 - 1, (experts, k // 8, n), generator=g, dtype=torch.int32)
        s = (torch.rand((experts, k // w4.GROUP, n), generator=g) * 0.018 + 0.002).half()
        z = None if sym else torch.randint(-2**31, 2**31 - 1, (experts, k // w4.GROUP, n // 8), generator=g, dtype=torch.int32)
        return q.to(device), s.to(device), None if z is None else z.to(device)

    gq, gs, gz = proj(hidden, 2 * inter)
    dq, ds, dz = proj(inter, hidden)
    return w4.W4ExpertBank(gq, gs, dq, ds, gz, dz, requant=requant, block=block, gemm=gemm)


def routing(tokens: int, experts: int, top_k: int, hidden: int, *, dtype, device, seed: int = 1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((tokens, hidden), generator=g).to(device=device, dtype=dtype)
    logits = (torch.randn((tokens, experts), generator=g) * 2).to(device=device, dtype=dtype)
    w, idx = w4.topk_route(logits, top_k)
    r = torch.randn((tokens, hidden), generator=g).to(device=device, dtype=torch.float32)
    return x, idx, w, r


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def timed(fn, *, repeat: int, warmup: int, device) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(repeat):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def compare(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    return {"rel": float((a - b).norm() / b.norm().clamp_min(1e-300)), "max_abs": float((a - b).abs().max()),
            "cos": float(torch.nn.functional.cosine_similarity(a, b, dim=0))}


def bench(a) -> dict[str, Any]:
    device, dtype = a.device, DTYPES[a.dtype]
    bank = random_bank(a.experts, a.hidden, a.inter, device=device, sym=not a.asym, seed=a.seed, requant=a.requant, block=a.block)
    x, idx, w, r = routing(a.tokens, a.experts, a.top_k, a.hidden, dtype=dtype, device=device, seed=a.seed + 1)
    res: dict[str, Any] = {"device": str(device), "dtype": a.dtype, "experts": a.experts, "tokens": a.tokens, "hidden": a.hidden,
                           "inter": a.inter, "top_k": a.top_k, "requant": a.requant, "sym": not a.asym, "block": bank.block,
                           "experts_hit": int(torch.unique(idx).numel()), "torch": torch.__version__, "paths": {}}
    if torch.device(device).type == "cuda":
        res["gpu"] = torch.cuda.get_device_name()
    outs = {}
    for name in a.paths.split(","):
        path, gemm = PATHS[name]
        bank.path, bank.gemm = path, gemm or a.gemm
        rec: dict[str, Any] = {}
        if path == "bulk":
            rec["gemm"] = w4.resolve_gemm(bank.gemm, x, (a.hidden, 2 * a.inter, a.inter))

        def fwd():
            with torch.no_grad():
                return bank(x, idx, w)

        def fwd_bwd():
            xx, ww = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
            y = bank(xx, idx, ww)
            (y.float() * r).sum().backward()
            return y.detach(), xx.grad, ww.grad

        for tag, fn in (("nograd", fwd), ("grad", fwd_bwd)):
            if tag == "grad" and a.no_grad:
                continue
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            sec, out = timed(fn, repeat=a.repeat, warmup=a.warmup, device=device)
            rec[f"{tag}_s"] = round(sec, 5)
            rec[f"{tag}_tok_s"] = round(a.tokens / sec)
            if torch.device(device).type == "cuda":
                rec[f"{tag}_peak_extra_gib"] = round((torch.cuda.max_memory_allocated() - base) / 2**30, 3)
            if tag == "grad":
                outs[name] = out
            elif a.no_grad:
                outs[name] = (out,)
        res["paths"][name] = rec
        print(json.dumps({name: rec}), flush=True)
    if w4._GROUPED_FAILED:
        res["grouped_mm_failed"] = w4._GROUPED_FAILED[0]
    ref = "loop" if "loop" in outs else None
    tol = TOL[dtype]
    res["diff_vs_loop"], res["ok"] = {}, True
    for name, out in outs.items():
        if ref is None or name == ref:
            continue
        d = {k: compare(o, rr) for k, o, rr in zip(("y", "grad_x", "grad_w"), out, outs[ref])}
        res["diff_vs_loop"][name] = d
        res["ok"] = res["ok"] and all(v["rel"] <= tol for v in d.values())
        for tag in ("nograd", "grad"):
            if f"{tag}_s" in res["paths"][name]:
                res["paths"][name][f"{tag}_speedup_vs_loop"] = round(res["paths"][ref][f"{tag}_s"] / res["paths"][name][f"{tag}_s"], 2)
    res["tol_rel"] = tol
    # dequant alone: the reference per-expert effective_weight vs one expert_stack call over a block
    n = min(bank.block, a.experts)
    zs = [None if bank.gu_qzeros is None else bank.gu_qzeros[e] for e in range(n)]
    ref_s, _ = timed(lambda: [w4.effective_weight(bank.gu_qweight[e], bank.gu_scales[e], zs[e], dtype=dtype, requant=a.requant)
                              for e in range(n)], repeat=a.repeat, warmup=1, device=device)
    blk_s, _ = timed(lambda: w4.expert_stack(bank.gu_qweight, bank.gu_scales, bank.gu_qzeros, slice(0, n), dtype=dtype, requant=a.requant),
                     repeat=a.repeat, warmup=1, device=device)
    res["dequant_gate_up_ms_per_expert"] = {"reference": round(ref_s / n * 1e3, 4), "stack": round(blk_s / n * 1e3, 4)}
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--experts", type=int, default=None, help="kept experts in the bank (CUDA default 320, CPU 32)")
    p.add_argument("--tokens", type=int, default=None, help="tokens per call (CUDA default 8192, CPU 512)")
    p.add_argument("--hidden", type=int, default=None, help="CUDA default 2560 (Flash-Next), CPU 512")
    p.add_argument("--inter", type=int, default=None, help="expert intermediate size (CUDA default 640, CPU 256)")
    p.add_argument("--top-k", type=int, default=None, help="CUDA default 10, CPU 4")
    p.add_argument("--dtype", default=None, choices=sorted(DTYPES), help="CUDA default bf16, CPU fp32")
    p.add_argument("--requant", default=None, choices=[m for m in w4.REQUANT_MODES if m])
    p.add_argument("--asym", action="store_true", help="random asymmetric zeros instead of sym (Intel's experts are sym)")
    p.add_argument("--block", type=int, default=None, help="experts per dequant block (default ROUTER_KD_EXPERT_BLOCK or 64)")
    p.add_argument("--gemm", default="auto", choices=w4.GEMM_MODES)
    p.add_argument("--paths", default="loop,bulk", help=f"comma list of {sorted(PATHS)}")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--no-grad", action="store_true", help="time the no-grad forward only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true", help="exit 3 if bulk differs from the loop beyond the tolerance")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    cuda = torch.device(a.device).type == "cuda"
    for name, gpu, cpu in (("experts", 320, 32), ("tokens", 8192, 512), ("hidden", 2560, 512), ("inter", 640, 256), ("top_k", 10, 4),
                           ("dtype", "bf16", "fp32")):
        if getattr(a, name) is None:
            setattr(a, name, gpu if cuda else cpu)
    res = bench(a)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"BENCH_EXPERTS": {k: v for k, v in res.items() if k != "diff_vs_loop"},
                      "max_rel_vs_loop": {n: max(v["rel"] for v in d.values()) for n, d in res["diff_vs_loop"].items()}}))
    return 3 if a.check and not res["ok"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
