#!/usr/bin/env python3
"""Stream a Torch GPU trace into a reproducible kernel-time split (bounded RAM).

Kernel-duration shares are not wall-time shares. GPU-uncovered time is an upper
bound for host/scheduler gaps; copies are included in GPU activity. Drafter CUDA
elapsed timings, when present, are an inclusive component rather than another
disjoint kernel category.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re


def events(stream):
    decoder = json.JSONDecoder()
    buffer = ""
    while '"traceEvents"' not in buffer:
        part = stream.read(65536)
        if not part:
            raise ValueError("traceEvents array not found")
        buffer += part
    pos = buffer.index("[", buffer.index('"traceEvents"')) + 1
    separators = re.compile(r"[\s,]*")
    while True:
        pos = separators.match(buffer, pos).end()
        if pos < len(buffer) and buffer[pos] == "]":
            return
        try:
            event, end = decoder.raw_decode(buffer, pos)
        except json.JSONDecodeError:
            more = stream.read(1024 * 1024)
            if not more:
                raise ValueError("truncated event array")
            buffer, pos = buffer[pos:] + more, 0
            continue
        yield event
        pos = end


def category(name):
    s = name.lower()
    if "nccl" in s:
        return "NCCL all-reduce" if "allreduce" in s or "all_reduce" in s else "NCCL all-gather" if "allgather" in s or "all_gather" in s else "NCCL other"
    if "marlin" in s or "nvfp4" in s:
        return "Marlin/NVFP4 GEMM"
    if any(x in s for x in ("gemm", "cutlass", "matmul", "xmma")):
        return "other GEMM (FP8/bf16)"
    if any(x in s for x in ("delta_rule", "gdn", "gated_delta", "recurrent", "causal_conv", "conv1d")):
        return "GDN/linear attention"
    if any(x in s for x in ("attention", "attn", "softcap")):
        return "full attention"
    if any(x in s for x in ("topk", "topp", "sample", "gumbel", "reject", "argmax", "softmax")):
        return "sampler/rejection"
    if "quant" in s:
        return "quantization"
    return "other GPU"


def union_duration(intervals):
    intervals.sort()
    total, start, end = 0.0, None, None
    for a, b in intervals:
        if start is None:
            start, end = a, b
        elif a <= end:
            end = max(end, b)
        else:
            total += end - start
            start, end = a, b
    return total + (end - start if start is not None else 0)


def analyze(path):
    duration, calls, top = Counter(), Counter(), Counter()
    intervals, count, first = defaultdict(list), 0, None
    with gzip.open(path, "rt") as stream:
        for event in events(stream):
            count += 1
            cat = event.get("cat", "")
            if event.get("ph") != "X" or "dur" not in event:
                continue
            if cat == "kernel":
                name, value = event["name"], float(event["dur"])
                key = category(name)
                duration[key] += value
                calls[key] += 1
                top[name] += value
                if first is None:
                    first = event
            if cat == "kernel" or cat in ("gpu_memcpy", "gpu_memset"):
                args = event.get("args") or {}
                device = str(args.get("device", args.get("Device Id", event.get("pid"))))
                intervals[device].append((float(event["ts"]), float(event["ts"]) + float(event["dur"])))
    total = sum(duration.values())
    activity = {}
    for device, rows in intervals.items():
        start, end = min(a for a, b in rows), max(b for a, b in rows)
        busy = union_duration(rows)
        activity[device] = {"span_seconds": (end - start) / 1e6,
                            "gpu_active_union_seconds": busy / 1e6,
                            "gpu_uncovered_seconds_upper_bound": (end - start - busy) / 1e6}
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "events": count, "first_kernel": first, "summed_kernel_seconds": total / 1e6,
        "kernel_categories": {k: {"seconds": value / 1e6, "share": value / total, "calls": calls[k]}
                              for k, value in duration.most_common()},
        "top_kernels": [{"name": name, "seconds": value / 1e6} for name, value in top.most_common(25)],
        "gpu_activity": activity}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.trace)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("events", "summed_kernel_seconds", "kernel_categories", "top_kernels", "gpu_activity")}, indent=2))


if __name__ == "__main__":
    main()
