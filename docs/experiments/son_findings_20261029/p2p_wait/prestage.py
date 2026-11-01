import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, collections
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
idx = {(c["s"], c["ci"], min(c["a"], c["b"])): c for c in calls}
rs_ci = sorted({c["ci"] for c in calls if c["kind"] == "rs"})
ar2_ci = set(ci + 1 for ci in rs_ci)
bins = [0, 3, 8, 15, 30, 60, 1e9]
res = collections.defaultdict(list)
for c in calls:
    late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    sk = abs(c["ta"] - c["tb"])
    if c["kind"] == "rs":
        # exclude stalled
        if end - late - 40 > 60: continue
        cat = "rs(no stall)"
    elif c["kind"] == "ar":
        cat = "ar2" if c["ci"] in ar2_ci else "ar1/other"
    else:
        cat = "ag"
    for i in range(len(bins) - 1):
        if bins[i] <= sk < bins[i + 1]:
            res[(cat, i)].append(end - late)
for k in sorted(res):
    v = sorted(res[k])
    print("%-12s skew [%3g,%3g) n=%5d  late-arrival->end p50 %5.1f mean %5.1f p10 %5.1f" % (k[0], bins[k[1]], bins[k[1]+1], len(v), v[len(v)//2], sum(v)/len(v), v[len(v)//10]))
