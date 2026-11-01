import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, bisect
R = load(sys.argv[1])
C = pickle.load(open("calls.pkl", "rb"))
calls, o, ckeys = C["calls"], C["o"], C["ckeys"]
P = {}
for c in calls:
    P[(c["s"], c["ci"], c["a"])] = (c["ta"], c["da"], c["kind"])
    P[(c["s"], c["ci"], c["b"])] = (c["tb"], c["db"], c["kind"])
kinds = [kind(R[0]["occ"][k][0]) for k in ckeys]
# layer index: positions of rs in ckeys (g23 only)
rs_ci = [i for i, k in enumerate(ckeys) if kinds[i] == "rs" and k[0] == 23]
print("layers", len(rs_ci), "first rs ci", rs_ci[:3])
tpa = {0: 1, 1: 0, 2: 3, 3: 2}; dpa = {0: 2, 2: 0, 1: 3, 3: 1}
stall_cost = [0.0] * 16; moe_imb = [0.0] * 16; pre_imb = [0.0] * 16; nst = [0] * 16
for s in range(16):
    for ci in rs_ci:
        ag, rs, ar2 = ci - 1, ci, ci + 1
        assert kinds[ag] == "ag" and kinds[ar2] == "ar"
        # MoE segment: ag end -> rs start
        seg = [P[(s, rs, r)][0] - (P[(s, ag, r)][0] + P[(s, ag, r)][1]) for r in range(4)]
        moe_imb[s] += max(seg) - sum(seg) / 4
        # pre segment: ar1 end -> ag start (ar1 = ci-2)
        ar1 = ci - 2
        if kinds[ar1] == "ar":
            seg2 = [P[(s, ag, r)][0] - (P[(s, ar1, r)][0] + P[(s, ar1, r)][1]) for r in range(4)]
            pre_imb[s] += max(seg2) - sum(seg2) / 4
        for a, b in DP_PAIRS:
            ta, da, _ = P[(s, rs, a)]; tb, db, _ = P[(s, rs, b)]
            late = max(ta, tb); end = max(ta + da, tb + db)
            stuck = end - late - 40
            if stuck > 60:
                stall_cost[s] += stuck - 14; nst[s] += 1
print("stall cost ms/step:", " ".join("%.1f" % (x / 1000) for x in stall_cost), " mean %.2f" % (sum(stall_cost) / 16000), "stalls/step %.1f" % (sum(nst) / 16))
print("MoE segment imbalance (max-mean over 4 ranks) ms/step:", " ".join("%.2f" % (x / 1000) for x in moe_imb), " mean %.2f" % (sum(moe_imb) / 16000))
print("pre-ag segment imbalance (hc/router, ar1 end->ag start) ms/step mean %.2f" % (sum(pre_imb) / 16000))
# step-level: span per step on each rank (first g23 node start to next step's first g23 node start)
first = sorted(R[0]["occ"])[0]
for r in range(4):
    st = [R[r]["occ"][first][s][0] + o[r] for s in range(16)]
    print(SHORT[r], "graph23 start rel rank0:", " ".join("%.0f" % (st[s] - (R[0]["occ"][first][s][0])) for s in range(16)))
