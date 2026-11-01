import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, bisect
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
W = float(sys.argv[2]) if len(sys.argv) > 2 else 35.0
floor = {"ag": 67.0, "rs": 40.0, "ar": 38.9}
# push events: (start, src, dst, call id)
pushes = []
for i, c in enumerate(calls):
    pushes.append((c["ta"], c["a"], c["b"], i))
    pushes.append((c["tb"], c["b"], c["a"], i))
pushes.sort()
pst = [p[0] for p in pushes]
def foreign(i, c):
    lo = min(c["ta"], c["tb"]) - W
    hi = max(c["ta"], c["tb"]) + W
    j = bisect.bisect_left(pst, lo - W)
    out = []
    while j < len(pushes) and pushes[j][0] < hi:
        t, src, dst, k = pushes[j]
        if k != i and dst in (c["a"], c["b"]) and src not in (c["a"], c["b"]):
            # overlap with either of this call's push windows
            if abs(t - c["ta"]) < W or abs(t - c["tb"]) < W:
                out.append((calls[k]["kind"], src, dst, t))
        j += 1
    return out
res = {}
for i, c in enumerate(calls):
    late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    stuck = end - late - floor[c["kind"]]
    f = foreign(i, c)
    fk = tuple(sorted(set(x[0] for x in f)))
    res.setdefault((c["kind"], fk), []).append(stuck)
for k, v in sorted(res.items()):
    v.sort()
    print("%-3s foreign pushes into my GPUs: %-14s n=%5d  stuck mean %6.1f p50 %6.1f p90 %6.1f frac>100 %.2f" % (k[0], ",".join(k[1]) or "none", len(v), sum(v)/len(v), v[len(v)//2], v[int(.9*(len(v)-1))], sum(1 for x in v if x > 100)/len(v)))
