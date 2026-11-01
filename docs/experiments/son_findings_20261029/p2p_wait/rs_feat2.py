import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
# per (s, ci, rank) -> (start, dur, kind)
P = {}
for c in calls:
    P[(c["s"], c["ci"], c["a"])] = (c["ta"], c["da"], c["kind"])
    P[(c["s"], c["ci"], c["b"])] = (c["tb"], c["db"], c["kind"])
ckeys = C["ckeys"]
rows = []
for c in calls:
    if c["kind"] != "rs" or c["g"] != 23:
        continue
    s, ci = c["s"], c["ci"]
    a, b = c["a"], c["b"]           # DP pair (0,2) or (1,3)
    late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    stuck = end - late - 40
    pa, pb = (1 - a) if a < 2 else 0, None
    tpa = {0: 1, 1: 0, 2: 3, 3: 2}
    # TP partners of a and b start ar2 (ci+1)
    ar_a = P[(s, ci + 1, tpa[a])][0]; ar_b = P[(s, ci + 1, tpa[b])][0]
    # gap between my own rs start and my TP partner's ar2 start (positive = partner already in ar when I start rs)
    ga = c["ta"] - ar_a; gb = c["tb"] - ar_b
    rows.append(dict(stuck=stuck, ga=ga, gb=gb, gmax=max(ga, gb), gmin=min(ga, gb), late_gap=(late - (ar_a if c["ta"] > c["tb"] else ar_b))))
def summarize(name, sel):
    xs = sorted(r["stuck"] for r in sel)
    if not xs: print("%-50s n=0" % name); return
    print("%-50s n=%4d stuck mean %6.1f p50 %6.1f p90 %6.1f frac>150 %.2f" % (name, len(xs), sum(xs)/len(xs), xs[len(xs)//2], xs[int(.9*(len(xs)-1))], sum(1 for x in xs if x > 150)/len(xs)))
print("feature: how long before my rs start my TP partner started its ar2 (both ranks of the DP pair)")
for lo, hi in [(-1e9, -100), (-100, -20), (-20, 0), (0, 20), (20, 50), (50, 100), (100, 200), (200, 400), (400, 1e9)]:
    summarize(f"gmin (both partners in ar >= x before my rs) [{lo},{hi})", [r for r in rows if lo <= r["gmin"] < hi])
for lo, hi in [(-1e9, -100), (-100, -20), (-20, 0), (0, 20), (20, 50), (50, 100), (100, 200), (200, 400), (400, 1e9)]:
    summarize(f"gmax (at least one partner) [{lo},{hi})", [r for r in rows if lo <= r["gmax"] < hi])
for lo, hi in [(-1e9, -100), (-100, -20), (-20, 0), (0, 20), (20, 50), (50, 100), (100, 200), (200, 400), (400, 1e9)]:
    summarize(f"late rank's TP partner in ar before late rs [{lo},{hi})", [r for r in rows if lo <= r["late_gap"] < hi])
