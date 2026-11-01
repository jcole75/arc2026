import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, collections
C = pickle.load(open("calls.pkl", "rb"))
calls, ckeys = C["calls"], C["ckeys"]
idx = {(c["s"], c["ci"], c["a"]): c for c in calls}
rs_ci = sorted({c["ci"] for c in calls if c["kind"] == "rs"})
dp_of = {0: 0, 2: 0, 1: 1, 3: 1}  # DP pair keyed by tp index
acc = collections.defaultdict(float); n = collections.Counter()
for s in range(16):
    for ci in rs_ci:
        st = {}
        for a in (0, 1):
            c = idx[(s, ci, a)]
            late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
            st[a] = end - late - 40 > 60
        stalled = st[0] or st[1]
        for a in (0, 2):
            c = idx[(s, ci + 1, a)]
            ex = c["da"] + c["db"] - 2 * 38.9
            acc[("ar2", stalled)] += ex / 2; n[("ar2", stalled)] += 1
        for a in (0, 1):
            c = idx[(s, ci, a)]
            ex = c["da"] + c["db"] - 2 * 40
            acc[("rs", st[a])] += ex / 2; n[("rs", st[a])] += 1
for k in sorted(acc):
    print(k, "calls/step %.1f" % (n[k] / 16 / (2 if k[0] == "ar2" else 2)), "excess per rank-step %.2f ms" % (acc[k] / 16 / 2 / 1000), "mean per call per rank %.1f us" % (acc[k] / n[k]))
