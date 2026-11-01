import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, collections
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
idx = {}
for c in calls:
    idx[(c["s"], c["ci"], min(c["a"], c["b"]))] = c
floor = {"ag": 67.0, "rs": 40.0, "ar": 38.9}
other_of = {0: 1, 1: 0, 2: 0}  # pair keyed by min rank: DP pairs 0,1 ; TP pairs 0,2
res = collections.defaultdict(list)
for c in calls:
    m = min(c["a"], c["b"])
    om = {"ag": {0: 1, 1: 0}, "rs": {0: 1, 1: 0}, "ar": {0: 2, 2: 0}}[c["kind"]][m]
    oc = idx[(c["s"], c["ci"], om)]
    late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    olate = max(oc["ta"], oc["tb"]); oend = max(oc["ta"] + oc["da"], oc["tb"] + oc["db"])
    x = end - late - floor[c["kind"]]
    # other pair's transfer phase overlaps mine: other late arrival within my [late-40, end]
    d = olate - late
    b = "other pair transfers concurrently (|dlate|<20)" if abs(d) < 20 else ("other pair 20-60us offset" if abs(d) < 60 else "other pair >60us offset")
    res[(c["kind"], b)].append(x)
for k, v in sorted(res.items()):
    v.sort()
    print("%-3s %-48s n=%5d late->end excess mean %6.1f p50 %6.1f p90 %6.1f" % (k[0], k[1], len(v), sum(v)/len(v), v[len(v)//2], v[int(.9*(len(v)-1))]))
