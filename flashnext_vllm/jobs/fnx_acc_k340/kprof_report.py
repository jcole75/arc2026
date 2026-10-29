#!/usr/bin/env python3
"""Where an r64 decode step's GPU time goes, by port candidate: kprof_report.py <download>/acc_<arm>/kprof_<point> [--iterations N]

Reads the torch-profiler traces FNX_ACC_KPROF keeps (traces/*.pt.trace.json*, one per rank) and sorts every kernel
into the classes the ARC-3 -> FN-on-L4 port list is about, with ms per step, calls per step and us per call, per
rank and averaged over ranks. A step is one engine iteration (one MTP-1 verify step: target forward on 1 + 1 tokens
per lane, rejection, drafter forward). Unclassified kernels are listed by name so the table can be extended.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

CLASSES = [  # (class, port candidate it bears on, regex); first match wins
    ("moe_gemm", "F8 Marlin MoE block size", r"marlin_moe_wna16|fused_moe|moe_wna16"),
    ("moe_route", "F8 routing fusions", r"moeTopK|moeSoftmax|topk_softmax|grouped_topk|moe_align|moe_sum|_route|"
                                        r"_refill|count_and_sort|expert"),
    ("dense_int8", "(INT8 dense, in r64)", r"arc2_w8a16|(?<!moe_wna16::)\bmarlin::|humming"),
    ("p2p_comm", "(P2P, in r64)", r"_sum_kernel|_ag_kernel|_rs_kernel|_ar_kernel|p2p"),
    ("nccl", "comm", r"nccl"),
    ("qsa_attn", "F7 fused FP8/INT4 QSA decode", r"_qsa_(?!idx|index)|qsa.*(attn|decode|sparse|mqa)|flash_fwd|"
                                                 r"fmha|unified_attention|paged"),
    ("qsa_indexer", "kidx / kqsort (indexer + top-k)", r"indexer|persistent_topk|_rht_|hadamard|hada|fp8_mqa|"
                                                       r"mqa_logits|_idx"),
    ("kv_write", "KV cache writes / packing", r"reshape_and_cache|kv_cache|_kv_|cache_kernel|pack|quant_kv"),
    ("gdn_recur", "kgdn (GDN recurrent decode)", r"gdn|gated_delta|delta_rule|fused_recurrent|_replay"),
    ("gdn_conv", "kconv (short conv)", r"causal_conv|conv1d"),
    ("hc", "kfuse8 / HC fusions", r"_hc_"),
    ("sampler", "sampler / rejection (compact_reject)", r"topk_topp|rejection|_sample|gumbel|multinomial|argmax|"
                                                       r"mbtopk|gatherTopK|computeBlockDigitCounts|radix|softmax|logit"),
    ("bf16_gemm", "BF16 GEMMs (router, shared expert, drafter dense)", r"gemm|cutlass|cublas|splitK|gemv|xmma"),
    ("norm_act", "norms / activations / rope", r"rms|norm|silu|act_and_mul|rotary|rope"),
    ("copy_elem", "kqkvz / khfree / kdupe (copies, fills, elementwise)", r"copy|elementwise|fill|cat|index|scatter|"
                                                                         r"gather|reduce|where|cast|memcpy|memset"),
]
COMPILED = [(c, p, re.compile(rx, re.I)) for c, p, rx in CLASSES]


def classify(name: str, cat: str) -> str:
    if cat in ("gpu_memcpy", "gpu_memset"):
        return "copy_elem"
    for c, _, rx in COMPILED:
        if rx.search(name):
            return c
    return "other"


def load(path: Path) -> list:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        data = json.load(fh)
    ev = data.get("traceEvents", data if isinstance(data, list) else [])
    return [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]


def rank_table(path: Path, iters: int) -> dict:
    ev = load(path)
    if not ev:
        return {"file": path.name, "kernels": 0}
    span = (max(e["ts"] + e.get("dur", 0) for e in ev) - min(e["ts"] for e in ev)) / 1e3
    cls_us, cls_n, names = defaultdict(float), defaultdict(int), defaultdict(lambda: [0, 0.0])
    for e in ev:
        n, c = e.get("name", ""), classify(e.get("name", ""), e.get("cat", ""))
        cls_us[c] += e.get("dur", 0)
        cls_n[c] += 1
        names[(c, n[:150])][0] += 1
        names[(c, n[:150])][1] += e.get("dur", 0)
    busy = sum(cls_us.values())
    return {"file": path.name, "span_ms_per_step": round(span / iters, 2), "kernel_ms_per_step": round(busy / 1e3 / iters, 2),
            "classes": {c: {"ms": round(cls_us[c] / 1e3 / iters, 3), "calls": round(cls_n[c] / iters, 1)}
                        for c in sorted(cls_us, key=lambda c: -cls_us[c])},
            "kernels": [{"class": c, "name": n, "calls": round(k / iters, 1), "us_per_call": round(us / k, 1),
                         "ms": round(us / 1e3 / iters, 3)}
                        for (c, n), (k, us) in sorted(names.items(), key=lambda kv: -kv[1][1])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_dir", type=Path)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    kp = json.loads((a.arm_dir / "point.json").read_text()) if (a.arm_dir / "point.json").exists() else {}
    iters = a.iterations or kp.get("iters") or 16
    w = kp.get("window", {})
    print(f"{a.arm_dir.name}: {kp.get('lanes')} lanes x {kp.get('depth')} deep, decode {w.get('gen_tok_s')} tok/s, "
          f"running {w.get('running_mean')}, accept {w.get('spec_accept_len')}, {iters} profiled steps")
    tables = [rank_table(p, iters) for p in sorted((a.arm_dir / "traces").glob("*.pt.trace.json*"))]
    tables = [t for t in tables if t.get("kernels")]
    if not tables:
        print("no traces")
        return
    allc = sorted({c for t in tables for c in t["classes"]}, key=lambda c: -sum(t["classes"].get(c, {}).get("ms", 0)
                                                                                for t in tables))
    port = {c: p for c, p, _ in CLASSES}
    print(f"{'class':12} " + " ".join(f"{'r' + str(i):>8}" for i in range(len(tables))) + f" {'mean':>8} {'calls':>6}  candidate")
    for c in allc:
        ms = [t["classes"].get(c, {}).get("ms", 0.0) for t in tables]
        calls = sum(t["classes"].get(c, {}).get("calls", 0) for t in tables) / len(tables)
        print(f"{c:12} " + " ".join(f"{x:8.2f}" for x in ms) + f" {sum(ms) / len(ms):8.2f} {calls:6.0f}  {port.get(c, '')}")
    print(f"{'kernel sum':12} " + " ".join(f"{t['kernel_ms_per_step']:8.2f}" for t in tables))
    print(f"{'span':12} " + " ".join(f"{t['span_ms_per_step']:8.2f}" for t in tables))
    print(f"\ntop kernels, rank 0 ({tables[0]['file']}):")
    for k in tables[0]["kernels"][:a.top]:
        print(f"  {k['ms']:7.3f} ms  {k['calls']:6.1f} x {k['us_per_call']:8.1f} us  {k['class']:11} {k['name'][:110]}")
    other = [k for k in tables[0]["kernels"] if k["class"] == "other"][:15]
    if other:
        print("\nunclassified (rank 0):")
        for k in other:
            print(f"  {k['ms']:7.3f} ms  {k['calls']:6.1f} x {k['us_per_call']:8.1f} us  {k['name'][:120]}")
    (a.arm_dir / "kprof_report.json").write_text(json.dumps(tables, indent=1) + "\n")


if __name__ == "__main__":
    main()
