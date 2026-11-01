import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
floor = {"ag": 67.0, "rs": 40.0, "ar": 38.9}
T0 = min(c["ta"] for c in calls)
ev = []
for c in calls:
    late_start = max(c["ta"], c["tb"])
    end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    late_dur = end - late_start  # time from late arrival to end
    ev.append((late_dur - floor[c["kind"]], c))
import collections
for k in ("ag", "rs", "ar"):
    xs = sorted(e for e, c in ev if c["kind"] == k)
    n = len(xs)
    print(k, "late-arrival-to-end excess: p50 %.1f p75 %.1f p90 %.1f p95 %.1f p99 %.1f max %.1f" % tuple(xs[int(p*(n-1))] for p in (.5,.75,.9,.95,.99,1.0)))
    hist = collections.Counter(min(int(e // 50) * 50, 800) for e in xs)
    print("   hist", sorted(hist.items()))
st = sorted([(c["ta"], e, c) for e, c in ev if e > 150], key=lambda t: t[0])
print("stuck calls (>150us beyond floor after both arrived):", len(st))
for t, e, c in st:
    print("  t=%.3f ms step %2d ci %3d g%d %s pair %s-%s stuck %.0f us" % ((t - T0)/1000, c["s"], c["ci"], c["g"], c["kind"], SHORT[c["a"]], SHORT[c["b"]], e))
