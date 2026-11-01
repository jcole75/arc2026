import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, statistics as st
from common import *
R = load(sys.argv[1])
nodes0 = sorted(R[0]["occ"])
coll = {k: [] for k in ("ag", "rs", "ar")}
for key in nodes0:
    x = R[0]["occ"][key][0]
    k = kind(x)
    if k:
        coll[k].append(key)
print({k: len(v) for k, v in coll.items()})
def end_diffs(a, b, keys):
    d = []
    for key in keys:
        for s in range(16):
            xa, xb = R[a]["occ"][key][s], R[b]["occ"][key][s]
            d.append((xa[0] + xa[1]) - (xb[0] + xb[1]))
    return d
def q(v, p):
    v = sorted(v); return v[int(p * (len(v) - 1))]
for (a, b), keys in [(p, coll["ag"] + coll["rs"]) for p in DP_PAIRS] + [(p, coll["ar"]) for p in TP_PAIRS]:
    d = end_diffs(a, b, keys)
    print(SHORT[a], SHORT[b], "n", len(d), "end diff median %.2f p10 %.2f p90 %.2f p1 %.2f p99 %.2f" % (st.median(d), q(d, .1), q(d, .9), q(d, .01), q(d, .99)))
    # per kind
    for k in ("ag", "rs", "ar"):
        kk = [x for x in keys if x in coll[k]]
        if kk:
            d = end_diffs(a, b, kk)
            print("   ", k, "median %.2f p10 %.2f p90 %.2f" % (st.median(d), q(d, .1), q(d, .9)))
    # start-diff distribution vs end diff
