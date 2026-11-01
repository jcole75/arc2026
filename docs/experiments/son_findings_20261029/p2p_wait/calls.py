import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle
R = load(sys.argv[1])
# offsets (us) to add to each rank's clock: least squares from pair end medians
# measured: e(d0t0)-e(d1t0)=-0.54, e(d0t1)-e(d1t1)=-0.64, e(d0t0)-e(d0t1)=-0.70, e(d1t0)-e(d1t1)=0.29
# solve with o0 = 0: x = o values; constraint t_a + o_a - (t_b + o_b) ~ 0 -> o_a - o_b = -(diff)
import itertools
eqs = [((0, 2), 0.54), ((1, 3), 0.64), ((0, 1), 0.70), ((2, 3), -0.29)]
# simple: least squares by brute iteration
o = [0.0, 0.0, 0.0, 0.0]
for _ in range(2000):
    for (a, b), v in eqs:
        r = (o[a] - o[b]) - v
        o[a] -= 0.25 * r
        o[b] += 0.25 * r
m = o[0]; o = [x - m for x in o]
print("offsets", [round(x, 2) for x in o])
keys = sorted(R[0]["occ"])
ckeys = [k for k in keys if kind(R[0]["occ"][k][0]) or "nccl" in R[0]["occ"][k][0][2]]
def ev(r, key, s):
    x = R[r]["occ"][key][s]
    return x[0] + o[r], x[1], x
calls = []  # dicts
for s in range(16):
    for ci, key in enumerate(ckeys):
        x0 = R[0]["occ"][key][s]
        k = kind(x0)
        if not k:
            continue
        pairs = DP_PAIRS if k in ("ag", "rs") else TP_PAIRS
        for a, b in pairs:
            ta, da, _ = ev(a, key, s)
            tb, db, _ = ev(b, key, s)
            calls.append(dict(s=s, ci=ci, key=key, kind=k, g=key[0], a=a, b=b, ta=ta, tb=tb, da=da, db=db))
pickle.dump(dict(calls=calls, o=o, ckeys=ckeys), open("calls.pkl", "wb"))
floor = {k: min(min(c["da"], c["db"]) for c in calls if c["kind"] == k) for k in ("ag", "rs", "ar")}
print("floor", floor)
def q(v, p):
    v = sorted(v); return v[int(p * (len(v) - 1))] if v else float("nan")
for k in ("ag", "rs", "ar"):
    cs = [c for c in calls if c["kind"] == k]
    durs = [c["da"] for c in cs] + [c["db"] for c in cs]
    tot = sum(durs) / 16 / 4  # per rank per step
    flo = floor[k] * len(durs) / 16 / 4
    skew = [abs(c["ta"] - c["tb"]) for c in cs]
    # early rank's excess vs skew
    exc_early = [ (c["da"] if c["ta"] < c["tb"] else c["db"]) - floor[k] for c in cs]
    exc_late = [ (c["db"] if c["ta"] < c["tb"] else c["da"]) - floor[k] for c in cs]
    print(f"{k}: calls/step/rank {len(durs)/64:.0f}  ms/step/rank {tot/1000:.2f}  floor {flo/1000:.2f}  excess {(tot-flo)/1000:.2f}")
    print(f"    skew p50 {q(skew,.5):.1f} p90 {q(skew,.9):.1f} mean {sum(skew)/len(skew):.1f};  early-rank excess mean {sum(exc_early)/len(cs):.1f}, late-rank excess mean {sum(exc_late)/len(cs):.1f} p50 {q(exc_late,.5):.1f} p90 {q(exc_late,.9):.1f}")
    # sum of skew per rank-step: sum over calls skew / (16 * 4) * 2? each call has 2 ranks, early one waits skew
    print(f"    sum skew per rank-step {sum(skew)/16/4/1000:.2f} ms ;  early excess - skew mean {sum(e - s for e, s in zip(exc_early, skew))/len(cs):.1f}")
