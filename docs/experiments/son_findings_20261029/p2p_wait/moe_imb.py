import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, collections
R = load(sys.argv[1])
C = pickle.load(open("calls.pkl", "rb"))
calls, o, ckeys = C["calls"], C["o"], C["ckeys"]
P = {}
for c in calls:
    P[(c["s"], c["ci"], c["a"])] = (c["ta"], c["da"], c["kind"])
    P[(c["s"], c["ci"], c["b"])] = (c["tb"], c["db"], c["kind"])
kinds = [kind(R[0]["occ"][k][0]) for k in ckeys]
keys = sorted(R[0]["occ"])
pos = {k: i for i, k in enumerate(keys)}
rs_ci = [i for i, k in enumerate(ckeys) if kinds[i] == "rs" and k[0] == 23]
# kernels between ag and rs nodes (node order) per rank
xs, ys, late_cnt = [], [], collections.Counter()
marl = collections.defaultdict(list)
for ci in rs_ci:
    kag, krs = ckeys[ci - 1], ckeys[ci]
    seg_keys = keys[pos[kag] + 1: pos[krs]]
    for s in range(16):
        tot = {}
        for r in range(4):
            tot[r] = sum(R[r]["occ"][k][s][1] for k in seg_keys if "marlin_moe" in R[r]["occ"][k][s][2])
            marl[r].append(tot[r])
        for a, b in DP_PAIRS:
            sk = P[(s, ci, a)][0] - P[(s, ci, b)][0]
            xs.append(tot[a] - tot[b]); ys.append(sk)
        seg = {r: P[(s, ci, r)][0] for r in range(4)}
        late_cnt[max(seg, key=seg.get)] += 1
n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
cov = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/n
vx = sum((x-mx)**2 for x in xs)/n; vy = sum((y-my)**2 for y in ys)/n
print("DP-pair rs start skew vs Marlin-MoE duration difference: corr %.3f, slope %.2f, sd(diff) %.1f us, sd(skew) %.1f us" % (cov/(vx*vy)**.5, cov/vx, vx**.5, vy**.5))
print("last of 4 to reach rs:", {SHORT[k]: v for k, v in late_cnt.items()})
for r in range(4):
    v = sorted(marl[r]); print(SHORT[r], "Marlin MoE per layer: mean %.1f p10 %.1f p90 %.1f" % (sum(v)/len(v), v[len(v)//10], v[9*len(v)//10]))
# per-layer max-mean of Marlin time
