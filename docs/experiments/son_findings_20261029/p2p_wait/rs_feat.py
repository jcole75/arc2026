import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
idx = {(c["s"], c["ci"], c["a"]): c for c in calls}
rows = []
for c in calls:
    if c["kind"] != "rs" or c["g"] != 23:
        continue
    other = idx[(c["s"], c["ci"], 1 - c["a"])]  # pairs (0,2),(1,3): a in {0,1}
    late = max(c["ta"], c["tb"]); early = min(c["ta"], c["tb"])
    end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    stuck = end - late - 40
    o_late = max(other["ta"], other["tb"]); o_end = max(other["ta"] + other["da"], other["tb"] + other["db"])
    o_early = min(other["ta"], other["tb"])
    # next call: TP ar of other pair begins when other pair's rs ends (+ ~5us)
    rows.append(dict(stuck=stuck, skew=late - early, o_end_minus_late=o_end - late, o_late_minus_late=o_late - late,
                     o_early_minus_early=o_early - early, pair=c["a"], ci=c["ci"], s=c["s"]))
def summarize(name, sel):
    xs = [r["stuck"] for r in sel]
    if not xs: print(name, "n=0"); return
    xs.sort()
    print("%-55s n=%4d stuck mean %6.1f p50 %6.1f p90 %6.1f frac>150 %.2f" % (name, len(xs), sum(xs)/len(xs), xs[len(xs)//2], xs[int(.9*(len(xs)-1))], sum(1 for x in xs if x > 150)/len(xs)))
summarize("all", rows)
summarize("pair tp0", [r for r in rows if r["pair"] == 0])
summarize("pair tp1", [r for r in rows if r["pair"] == 1])
# who arrives last overall
summarize("this pair's late rank is the last of 4 to arrive", [r for r in rows if r["o_late_minus_late"] < 0])
summarize("other pair's late rank arrives after mine", [r for r in rows if r["o_late_minus_late"] >= 0])
summarize("other pair finished rs before my late arrival", [r for r in rows if r["o_end_minus_late"] < 0])
summarize("other pair finished rs after my late arrival", [r for r in rows if r["o_end_minus_late"] >= 0])
for lo, hi in [(-1e9, -200), (-200, -100), (-100, -50), (-50, 0), (0, 50), (50, 100), (100, 200), (200, 1e9)]:
    summarize(f"other pair late arrival - my late arrival in [{lo},{hi})", [r for r in rows if lo <= r["o_late_minus_late"] < hi])
for lo, hi in [(0, 10), (10, 30), (30, 60), (60, 100), (100, 200), (200, 1e9)]:
    summarize(f"my skew in [{lo},{hi})", [r for r in rows if lo <= r["skew"] < hi])
# by layer position
import collections
by = collections.defaultdict(list)
for r in rows: by[r["ci"]].append(r["stuck"])
print("per-layer mean stuck:", " ".join("%d" % (sum(v)/len(v)) for k, v in sorted(by.items())))
bys = collections.defaultdict(list)
for r in rows: bys[r["s"]].append(r["stuck"])
print("per-step total stuck per pair (ms):", " ".join("%.1f" % (sum(v)/2/1000) for k, v in sorted(bys.items())))
