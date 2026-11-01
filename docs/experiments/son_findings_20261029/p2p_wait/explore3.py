import pickle, sys, collections
res = pickle.load(open(sys.argv[1], "rb"))
names = [k for k in res if not k.endswith("__ann")]
maps = {}
for n in names:
    r = res[n]
    m = {}
    for x in r:
        if x[8] in (23, 38):
            key = (x[8], x[9])
            m.setdefault(key, collections.Counter())[x[2]] += 1
    maps[n] = m
    print(n, "nodes g23", sum(1 for k in m if k[0]==23), "g38", sum(1 for k in m if k[0]==38),
          "per-node counts", collections.Counter(sum(c.values()) for c in m.values()))
b = maps[names[0]]
for n in names[1:]:
    m = maps[n]
    same = sum(1 for k in b if k in m and list(m[k]) == list(b[k]))
    print(n, "nodes matching name", same, "of", len(b))
# order of node ids within one replay vs time
r0 = res[names[0]]
g = [x for x in r0 if x[8] == 23]
first = g[:2649]
nid = [x[9] for x in first]
print("node id monotone in time fraction", sum(1 for a, c in zip(nid, nid[1:]) if c > a) / len(nid))
print(min(nid), max(nid))
