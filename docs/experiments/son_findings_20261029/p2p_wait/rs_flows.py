import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, itertools
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
P = {}
for c in calls:
    P[(c["s"], c["ci"], c["a"])] = (c["ta"], c["da"], c["kind"])
    P[(c["s"], c["ci"], c["b"])] = (c["tb"], c["db"], c["kind"])
tpa = {0: 1, 1: 0, 2: 3, 3: 2}
W = float(sys.argv[2]) if len(sys.argv) > 2 else 35.0
def ov(a, b, w=W):
    return abs(a - b) < w
rows = []
for c in calls:
    if c["kind"] != "rs" or c["g"] != 23:
        continue
    s, ci = c["s"], c["ci"]
    if c["ta"] <= c["tb"]:
        E, L = c["a"], c["b"]
    else:
        E, L = c["b"], c["a"]
    tE, tL = P[(s, ci, E)][0], P[(s, ci, L)][0]
    end = max(c["ta"] + c["da"], c["tb"] + c["db"])
    stuck = end - tL - 40
    aL = P[(s, ci + 1, tpa[L])][0]; aE = P[(s, ci + 1, tpa[E])][0]
    rows.append(dict(stuck=stuck, f13=ov(aL, tE), f23=ov(aL, tL), f24=ov(aE, tL), f14=ov(aE, tE),
                     dl=tL - aL, de=tL - aE, skew=tL - tE))
def summ(name, sel):
    xs = sorted(r["stuck"] for r in sel)
    if not xs: print("%-60s n=0" % name); return
    print("%-60s n=%4d stuck mean %6.1f p50 %6.1f frac>150 %.2f" % (name, len(xs), sum(xs)/len(xs), xs[len(xs)//2], sum(1 for x in xs if x > 150)/len(xs)))
print("window", W)
for f23, f24 in itertools.product([False, True], repeat=2):
    summ(f"P_L->L overlaps L->E: {f23!s:5}  P_E->E overlaps L->E: {f24!s:5}", [r for r in rows if r["f23"] == f23 and r["f24"] == f24])
for f13, f14 in itertools.product([False, True], repeat=2):
    summ(f"P_L->L overlaps E->L: {f13!s:5}  P_E->E overlaps E->L: {f14!s:5}", [r for r in rows if r["f13"] == f13 and r["f14"] == f14])
# 2D table: dl = L rs start - L's partner ar start ; de = L rs start - E's partner ar start
bins = [-1e9, -100, -50, -20, 0, 20, 50, 100, 1e9]
print("rows: dl bins (L_rs - aL); cols: de bins (L_rs - aE); cell: frac stuck>150 (n)")
for i in range(len(bins) - 1):
    line = "dl[%5.0f,%5.0f) " % (bins[i], bins[i+1])
    for j in range(len(bins) - 1):
        sel = [r for r in rows if bins[i] <= r["dl"] < bins[i+1] and bins[j] <= r["de"] < bins[j+1]]
        line += " %4.2f(%3d)" % (sum(1 for r in sel if r["stuck"] > 150)/len(sel), len(sel)) if sel else "     -    "
    print(line)
