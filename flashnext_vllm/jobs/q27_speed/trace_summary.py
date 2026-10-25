#!/usr/bin/env python3
"""Summarize a q27_speed profile (vLLM torch profiler chrome traces, one per TP rank): GPU kernel time per engine step by
class, so the 220 ms step (research loop 10-24 21:13: 40 ms fixed + 3.25 ms per lane) can be attributed.

  python trace_summary.py <arm dir with profile/>  [--iters 30]

Classes are regexes over kernel names; anything unmatched is listed under "other" with its top names, so a new kernel
family shows up instead of hiding. Per rank: kernel ms per step by class, the busy fraction of wall time, and the top
kernels. Compare two arms (n32 vs n56) to get the per-lane slope by class."""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
from pathlib import Path

CLASSES = [
    ("marlin_gemm", r"marlin|gptq|awq|fp4|nvfp4|w4a16"),
    ("other_gemm", r"gemm|cutlass|sm80_xmma|sm89|cublas|gemv|nvjet"),
    ("gdn_linear_attn", r"gdn|gated_delta|fla|chunk_|recurrent|causal_conv|conv1d|ssm|mamba|delta_rule"),
    ("attention", r"flash|attn|attention|paged|fmha|triton_unified|kv_cache|reshape_and_cache|int4_kv|dequant_kv"),
    ("nccl_allreduce", r"nccl|allreduce|all_reduce|reducescatter|allgather"),
    ("sampler_lmhead", r"sampl|rejection|topk|top_k|top_p|softmax|logits|argmax|gumbel|multinomial"),
    ("norm_act", r"norm|rms|layernorm|silu|gelu|act_and_mul|rotary|rope|embedding"),
    ("elementwise_copy", r"elementwise|vectorized|copy|fill|cat|index|scatter|gather|where|memcpy|memset|arange|reduce_kernel"),
]


def classify(name: str) -> str:
    low = name.lower()
    for cls, pat in CLASSES:
        if re.search(pat, low):
            return cls
    return "other"


def load(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        data = json.load(fh)
    return data["traceEvents"] if isinstance(data, dict) else data


def summarize(path: Path, iters: int) -> dict:
    ev = load(path)
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not kern:
        return {"file": path.name, "kernels": 0}
    t0 = min(e["ts"] for e in kern)
    t1 = max(e["ts"] + e.get("dur", 0) for e in kern)
    by_cls = collections.Counter()
    by_name = collections.Counter()
    for e in kern:
        by_cls[classify(e["name"])] += e.get("dur", 0)
        by_name[e["name"]] += e.get("dur", 0)
    wall_ms = (t1 - t0) / 1000
    busy_ms = sum(by_cls.values()) / 1000
    # engine steps: vLLM annotates iterations as user_annotation events when available; else assume `iters`
    steps = sum(1 for e in ev if e.get("cat") == "user_annotation" and re.search(r"execute_model|engine_step|iteration",
                                                                                   str(e.get("name", "")), re.I))
    steps = steps or iters
    return {"file": path.name, "kernels": len(kern), "steps": steps, "wall_ms_per_step": round(wall_ms / steps, 1),
            "gpu_busy_ms_per_step": round(busy_ms / steps, 1), "busy_frac": round(busy_ms / wall_ms, 2),
            "ms_per_step_by_class": {k: round(v / 1000 / steps, 2) for k, v in by_cls.most_common()},
            "top_kernels_ms_per_step": [(n[:90], round(v / 1000 / steps, 2)) for n, v in by_name.most_common(12)],
            "other_top": [(n[:90], round(v / 1000 / steps, 2)) for n, v in by_name.most_common(200)
                          if classify(n) == "other"][:8]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm_dir", type=Path)
    ap.add_argument("--iters", type=int, default=30, help="engine steps in the capture when the trace has no step marks")
    a = ap.parse_args()
    files = sorted(p for p in (a.arm_dir / "profile").rglob("*") if p.suffix in (".gz", ".json") and "capture_traces" not in str(p))
    if not files:
        raise SystemExit(f"no traces under {a.arm_dir / 'profile'}")
    out = [summarize(f, a.iters) for f in files]
    for s in out:
        print(json.dumps(s, indent=1))
    (a.arm_dir / "trace_summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
