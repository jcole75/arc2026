import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle
R = load(sys.argv[1])
C = pickle.load(open("calls.pkl", "rb"))
o = C["o"]; calls = C["calls"]
# all kernels per rank in aligned time
K = [[(x[0] + o[r], x[1], x[2], x[3], x[4], x[8], x[9]) for x in R[r]["raw"]] for r in range(4)]
import bisect
starts = [[k[0] for k in K[r]] for r in range(4)]
def window(r, t0, t1):
    i = bisect.bisect_left(starts[r], t0 - 3000)
    out = []
    for k in K[r][i:]:
        if k[0] > t1: break
        if k[0] + k[1] > t0:
            out.append(k)
    return out
rs = [c for c in calls if c["kind"] == "rs" and c["g"] == 23]
# rank by late-rank excess
def late_exc(c):
    return (c["db"] if c["ta"] < c["tb"] else c["da"]) - 40
rs.sort(key=late_exc, reverse=True)
for c in rs[:4]:
    t0 = min(c["ta"], c["tb"]) - 50
    t1 = max(c["ta"] + c["da"], c["tb"] + c["db"]) + 10
    print("=== step", c["s"], "ci", c["ci"], "pair", SHORT[c["a"]], SHORT[c["b"]], "starts %.1f %.1f durs %.1f %.1f" % (c["ta"]-t0, c["tb"]-t0, c["da"], c["db"]))
    for r in range(4):
        print("  --", SHORT[r])
        for k in window(r, t0, t1):
            if k[1] < 3: continue
            print("     %8.1f %8.1f  %-60s st%s g%s grid%s" % (k[0]-t0, k[0]+k[1]-t0, k[2][:60], k[3], k[5], k[4]))
