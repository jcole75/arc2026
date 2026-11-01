import pickle, sys, collections
res = pickle.load(open(sys.argv[1], "rb"))
names = [k for k in res if not k.endswith("__ann")]
for n in names:
    r = res[n]
    g = collections.Counter(x[8] for x in r)
    print(n, "graph ids", g.most_common(8))
r0 = res[names[0]]
# find step structure: gaps > 1ms in kernel activity
t0 = r0[0][0]
ends = []
last_end = r0[0][0]
gaps = []
for x in r0:
    if x[0] - last_end > 500:
        gaps.append((x[0]-t0, x[0]-last_end, x[2][:50], x[3], x[8]))
    last_end = max(last_end, x[0]+x[1])
print(len(gaps))
for g in gaps[:40]: print(g)
