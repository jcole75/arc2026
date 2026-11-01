import pickle, sys, collections
res = pickle.load(open(sys.argv[1], "rb"))
names = [k for k in res if not k.endswith("__ann")]
for n in names:
    print(n, "first ts", res[n][0][0], "last", res[n][-1][0])
r0 = res[names[0]]
c = collections.Counter((x[2][:30], x[8], x[3], x[4]) for x in r0 if x[2] in ("_sum_kernel", "_ag_kernel") or "nccl" in x[2])
for k, v in sorted(c.items(), key=lambda kv: -kv[1]): print(k, v/16)
# one-step listing of graph 23 by node order, around collectives
g = sorted({(x[8], x[9]): x for x in r0 if x[8] == 23}.values(), key=lambda x: x[9])
print(len(g))
for i, x in enumerate(g[:260]):
    print(i, x[9]-g[0][9], x[2][:70], x[3], x[4], round(x[1],1))
