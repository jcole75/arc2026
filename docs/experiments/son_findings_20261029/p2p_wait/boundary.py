import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, collections
C = pickle.load(open("calls.pkl", "rb"))
calls, ckeys = C["calls"], C["ckeys"]
floor = {"ag": 67.0, "rs": 40.0, "ar": 38.9}
per_ci = collections.defaultdict(list)
for c in calls:
    ex = (c["da"] - floor[c["kind"]]) + (c["db"] - floor[c["kind"]])
    per_ci[c["ci"]].append((ex / 2, c["ta"] - c["tb"], c))
print("ci kind graph: mean excess per rank (us), mean |skew|, mean signed skew a-b")
tot = collections.Counter()
for ci in sorted(per_ci):
    v = per_ci[ci]; c0 = v[0][2]
    tot[(c0["g"], c0["kind"])] += sum(x[0] for x in v) / 16 / 2
    if ci < 4 or ci > 192:
        print(ci, c0["kind"], c0["g"], "excess %.1f  |skew| %.1f  signed %.1f" % (sum(x[0] for x in v)/len(v), sum(abs(x[1]) for x in v)/len(v), sum(x[1] for x in v)/len(v)))
print({k: round(v/1000, 2) for k, v in tot.items()}, "ms per rank-step by graph/kind (excess over floor)")
