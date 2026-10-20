#!/usr/bin/env python3
"""Group GPU kernel time from torch-profiler (Kineto) traces into families, per trace file (= per rank).

Usage: profile_families.py TRACE_DIR OUT.json [--iterations N]
Prints one table per trace with ms per profiled iteration when --iterations is given.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

FAMILIES = [  # first match wins; order matters
    ("comm", r"nccl|allreduce|all_reduce|cross_device|custom_ar|reduce_scatter|allgather|all_gather"),
    ("moe_marlin", r"marlin.*moe|moe.*marlin|fused_moe|moe_align|moe_sum|topk_softmax|grouped_topk|expert"),
    ("gemm_marlin", r"marlin|gptq|awq|fp4|nvfp4|w4a16"),
    ("gemm_other", r"gemm|cutlass|xmma|cublas|sm\d+_.*(?:h|s|bf16)gemm|splitk|matmul|ampere_|ada_|cutlass_"),
    ("attention", r"flash|fmha|attn|attention|paged|unified_attention|reshape_and_cache|kv_cache|qsa|indexer"),
    ("linear_attn_gdn", r"gated_delta|delta_rule|fused_recurrent|chunk_|causal_conv|conv1d|mamba|ssm|fla_|gdn|_fwd_kernel"),
    ("sampling_logits", r"sampl|top_?k|top_?p|softmax|argmax|multinomial|gumbel|rejection|logit|penalt|exponential"),
    ("norm_act", r"rms|layernorm|layer_norm|silu|gelu|act_and_mul|rotary|rope"),
    ("elementwise_copy", r"elementwise|vectorized|copy|cat|index|scatter|gather|fill|add|mul|div|where|reduce|cast|to_"),
]
COMPILED = [(n, re.compile(p, re.I)) for n, p in FAMILIES]


def family(name: str, cat: str) -> str:
    if cat in ("gpu_memcpy", "gpu_memset"):
        return "memcpy_memset"
    for n, rx in COMPILED:
        if rx.search(name):
            return n
    return "other"


def load(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        data = json.load(fh)
    return data.get("traceEvents", data if isinstance(data, list) else [])


def analyze(path: Path, iterations: int | None) -> dict:
    events = [e for e in load(path) if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not events:
        return {"file": path.name, "kernels": 0}
    start = min(e["ts"] for e in events)
    end = max(e["ts"] + e.get("dur", 0) for e in events)
    fam_us, top = defaultdict(float), defaultdict(float)
    for e in events:
        f = family(e.get("name", ""), e.get("cat", ""))
        fam_us[f] += e.get("dur", 0)
        top[(f, e.get("name", "")[:120])] += e.get("dur", 0)
    busy = sum(fam_us.values())
    span = end - start
    res = {"file": path.name, "kernels": len(events), "span_ms": round(span / 1e3, 2), "kernel_ms": round(busy / 1e3, 2),
           "gpu_busy_frac": round(busy / span, 3) if span else None,
           "families_ms": {k: round(v / 1e3, 2) for k, v in sorted(fam_us.items(), key=lambda x: -x[1])},
           "families_share": {k: round(v / busy, 3) for k, v in sorted(fam_us.items(), key=lambda x: -x[1])},
           "top_kernels_ms": [[f, n, round(v / 1e3, 2)] for (f, n), v in sorted(top.items(), key=lambda x: -x[1])[:40]]}
    if iterations:
        res["per_iteration_ms"] = {k: round(v / 1e3 / iterations, 3) for k, v in sorted(fam_us.items(), key=lambda x: -x[1])}
        res["span_per_iteration_ms"] = round(span / 1e3 / iterations, 2)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--iterations", type=int, default=None)
    a = ap.parse_args(argv)
    files = sorted(p for p in a.trace_dir.rglob("*") if p.is_file() and (".json" in p.name or ".pt.trace" in p.name))
    results = []
    for p in files:
        try:
            r = analyze(p, a.iterations)
        except Exception as exc:  # noqa: BLE001
            r = {"file": p.name, "error": repr(exc)[:300]}
        results.append(r)
        print(json.dumps({k: r.get(k) for k in ("file", "kernels", "span_ms", "gpu_busy_frac", "families_share")}))
    a.out.write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
