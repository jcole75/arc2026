import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, bisect
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
W = 60.0
pushes = []
for i, c in enumerate(calls):
    pushes.append((c["ta"], c["a"], c["b"], i)); pushes.append((c["tb"], c["b"], c["a"], i))
pushes.sort(); pst = [p[0] for p in pushes]
for i, c in enumerate(calls):
    if c["kind"] not in ("ag", "ar"): continue
    lo = min(c["ta"], c["tb"]) - 2 * W; hi = max(c["ta"], c["tb"]) + W
    j = bisect.bisect_left(pst, lo)
    fs = []
    while j < len(pushes) and pushes[j][0] < hi:
        t, src, dst, k = pushes[j]
        if k != i and dst in (c["a"], c["b"]) and src not in (c["a"], c["b"]) and (abs(t - c["ta"]) < W or abs(t - c["tb"]) < W):
            fs.append((calls[k]["kind"], SHORT[src], SHORT[dst], round(t - min(c["ta"], c["tb"]), 1)))
        j += 1
    if fs and not (c["kind"] == "ar" and all(f[0] == "rs" for f in fs)):
        late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
        print(c["kind"], "s", c["s"], "ci", c["ci"], SHORT[c["a"]], "start %.1f" % 0 if c["ta"] <= c["tb"] else "", SHORT[c["a"]], round(c["ta"] - min(c["ta"], c["tb"]), 1), SHORT[c["b"]], round(c["tb"] - min(c["ta"], c["tb"]), 1), "end", round(end - min(c["ta"], c["tb"]), 1), "foreign", fs)
