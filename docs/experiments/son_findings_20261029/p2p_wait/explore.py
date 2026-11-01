import pickle, sys, collections
res = pickle.load(open(sys.argv[1], "rb"))
names = [k for k in res if not k.endswith("__ann")]
seqs = {n: [r[2] for r in res[n]] for n in names}
base = seqs[names[0]]
for n in names[1:]:
    diff = sum(1 for a, b in zip(base, seqs[n]) if a != b)
    print(n, "name mismatches vs rank0:", diff)
r0 = res[names[0]]
sc = collections.Counter(r[3] for r in r0)
print("stream counts", sc.most_common(10))
# per stream top names
for s, c in sc.most_common(6):
    nm = collections.Counter(r[2][:60] for r in r0 if r[3] == s)
    print(s, c, nm.most_common(5))
ann = res[names[0] + "__ann"]
ex = [a for a in ann if a[2].startswith("execute")]
for a in ex[:40]:
    print(a)
gl = [a for a in ann if a[2].startswith("gloo")]
print("gloo", len(gl), gl[:5])
