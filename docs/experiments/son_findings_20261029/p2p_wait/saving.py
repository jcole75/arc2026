import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pickle, collections
C = pickle.load(open("calls.pkl", "rb"))
calls = C["calls"]
by = collections.defaultdict(dict)
for c in calls:
    if c["kind"] == "rs":
        by[(c["s"], c["ci"])][c["a"]] = c
sav = [0.0] * 16; both = 0; nl = 0
NORMAL = 40 + 16  # typical late-arrival-to-end of an rs without a foreign push (floor 40 + mean 15.7)
for (s, ci), d in by.items():
    ends, cf = [], []
    for a, c in d.items():
        late = max(c["ta"], c["tb"]); end = max(c["ta"] + c["da"], c["tb"] + c["db"])
        ends.append(end); cf.append(min(end, late + NORMAL))
    nl += 1
    if sum(1 for e, f in zip(ends, cf) if e - f > 60) == 2: both += 1
    sav[s] += max(ends) - max(cf)
print("layers", nl, "layers where both DP pairs stall:", both)
print("wall saving if no rs stalls, ms/step:", " ".join("%.1f" % (x/1000) for x in sav), " mean %.2f" % (sum(sav)/16000))
