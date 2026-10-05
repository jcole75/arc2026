#!/usr/bin/env python3
"""Sum GPU kernel time by (shortened) kernel name in torch-profiler chrome traces; compare two windows.
usage: analyze_torch_trace.py <dirA> <dirB>"""
import collections
import glob
import json
import re
import sys


def load(d):
    tot = collections.Counter(); cnt = collections.Counter(); span = [float("inf"), 0.0]
    for f in glob.glob(f"{d}/**/*.json", recursive=True):
        try:
            ev = json.load(open(f)).get("traceEvents", [])
        except Exception:  # noqa: BLE001
            continue
        for e in ev:
            if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset") or "dur" not in e:
                continue
            n = re.sub(r"<.*", "", e.get("name", "?"))[:70]
            tot[n] += e["dur"]; cnt[n] += 1
            span[0] = min(span[0], e["ts"]); span[1] = max(span[1], e["ts"] + e["dur"])
    return tot, cnt, (span[1] - span[0]) / 1e3


(a, ca, sa), (b, cb, sb) = load(sys.argv[1]), load(sys.argv[2])
print(f"window A: {sum(a.values()) / 1e3:.1f} ms GPU busy over {sa:.0f} ms | window B: {sum(b.values()) / 1e3:.1f} ms over {sb:.0f} ms")
names = sorted(set(a) | set(b), key=lambda n: -(a[n] + b[n]))
print(f"{'kernel':70s} {'A ms':>9s} {'B ms':>9s} {'A n':>7s} {'B n':>7s}")
for n in names[:30]:
    print(f"{n:70s} {a[n] / 1e3:9.1f} {b[n] / 1e3:9.1f} {ca[n]:7d} {cb[n]:7d}")
