import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
R = load(sys.argv[1])
occ = R[0]["occ"]
keys = sorted(occ)
s = []
prev = None
for key in keys:
    x = occ[key][0]
    k = kind(x)
    if k or "nccl" in x[2]:
        s.append((key[0], key[1] - keys[0][1], k or x[2][:30], x[4][0], x[3]))
print(len(s))
line = []
for e in s:
    line.append("%s%s" % (e[2] if e[2] in ("ag","rs","ar") else "NCCL", "" if e[0]==23 else "(g38)"))
print(" ".join(line))
# what precedes each ar (2 kernels before in node order on same rank)
idx = {key: i for i, key in enumerate(keys)}
pre = collections.Counter()
for key in keys:
    x = occ[key][0]
    if kind(x) == "ar":
        p = occ[keys[idx[key]-1]][0]
        pre[p[2][:60]] += 1
print(pre)
# graph38 contents
g38 = [occ[k][0] for k in keys if k[0] == 38]
print([ (x[2][:40], round(x[1],1)) for x in g38][:137])
