import json, glob, os, re, sys, collections, subprocess
S = "/tmp/claude-1000/-home-jcole75-arc2026/93ba9d46-e260-4c23-9483-f92edd347b67/scratchpad"; H = S + "/hx"
R = "/home/jcole75/arc2026/"
sol = json.load(open(R + "data/arc-agi-2_evaluation_solutions.json"))
idmap = json.load(open(S + "/hxtools/idmap.json"))
outs = open(S + "/hxtools/outputs.txt").read().split()
def gt(o): t, k = o.split("_"); return sol[idmap[t]][int(k)]
def load(arm, o, p=1, key="grid"):
    f = f"{H}/out/{arm}/{o}_p{p}.json"
    try: return json.load(open(f)).get(key)
    except Exception: return None
def ok(g, o): return g is not None and g == gt(o)
# recompute code-repair grids from sol.py (what a harness would submit)
def run_sol(path, o):
    t, k = o.split("_")
    if not os.path.exists(path): return None, None
    r = subprocess.run([sys.executable, "-I", H + "/check.py", t, path, k], capture_output=True, text=True, timeout=120)
    m = re.search(r"transform\(test input \d+\) = (.*)", r.stdout); n = re.search(r"(\d+)/(\d+) demonstrations pass", r.stdout)
    g = json.loads(m.group(1)) if m else None
    return g, (n and n.group(1) == n.group(2))
def table(name, f, subset=outs):
    s = sum(ok(f(o), o) for o in subset); return s
res = {}
hB1 = {o: ok(load("hB", o, 1), o) for o in outs}; hB2 = {o: ok(load("hB", o, 2), o) for o in outs}
def paired(label, armf, subset=outs, base=None):
    base = base or hB1
    a = {o: ok(armf(o), o) for o in subset}
    w = [o for o in subset if a[o] and not base[o]]; l = [o for o in subset if base[o] and not a[o]]
    print(f"{label:38s} {sum(a.values()):2d}/{len(subset)}  base {sum(base[o] for o in subset):2d}  wins {len(w)} {w}  losses {len(l)} {l}")
    return a
print("== Haiku (paired vs baseline pass 1, ARC Prize prompt, no tools) ==")
print(f"baseline p1 {sum(hB1.values())}/42, p2 {sum(hB2.values())}/42, a1|a2 {sum(hB1[o] or hB2[o] for o in outs)}/42")
paired("(b) ledger prompt", lambda o: load("hL", o))
paired("(c) direct answer before code (hCfirst)", lambda o: load("hCfirst", o))
paired("(c) final after repair (as written)", lambda o: load("hC", o))
rec = {}; ap = {}
for o in outs: rec[o], ap[o] = run_sol(f"{H}/work/hC/{o}/sol.py", o)
def cfinal(o):  # harness rule: program output if all demos pass, else the model's written final
    return rec[o] if ap[o] else load("hC", o)
paired("(c) final, program output if all pass", cfinal)
cf = {o: ok(load("hCfirst", o), o) for o in outs}
paired("(c) final vs its own direct answer", cfinal, base=cf)
npass = sum(bool(ap[o]) for o in outs); prec = sum(ok(rec[o], o) for o in outs if ap[o])
print(f"   programs passing all demos: {npass}/42, test-correct when passing: {prec}/{npass}")
# selection: attempt_1 = direct, attempt_2 = program if all-pass and differs
def c2(o):
    a1 = load("hCfirst", o); a2 = rec[o] if ap[o] else load("hC", o)
    return ok(a1, o) or ok(a2, o)
print(f"(c) two attempts (direct, repaired) {sum(c2(o) for o in outs)}/42 vs baseline two passes {sum(hB1[o] or hB2[o] for o in outs)}/42")
later = [o for o in outs if not o.endswith('_0')]
print("== (a) later test inputs (12 outputs) ==")
paired("independent (baseline p1)", lambda o: load("hB", o), later)
paired("rule transfer from test 0", lambda o: load("hT", o), later)
paired("chained same conversation", lambda o: load("hCh", o), later)
paired("rule transfer vs chained", lambda o: load("hT", o), later, base={o: ok(load("hCh", o), o) for o in later})
print("== (d) selection from a pool of 3 no-tool samples (hB p1, hB p2, hL p1) ==")
def pool(o):
    c = []
    for arm, p in (("hB", 1), ("hB", 2), ("hL", 1)):
        f = f"{H}/out/{arm}/{o}_p{p}.json"
        try: j = json.load(open(f))
        except Exception: continue
        if j.get("grid") is not None: c.append((j["grid"], (j.get("rule") or "").lower()))
    return c
def sel_vote(c):
    cnt = collections.Counter(json.dumps(g) for g, _ in c); order = []
    for g, _ in c:
        if json.dumps(g) not in order: order.append(json.dumps(g))
    order.sort(key=lambda x: -cnt[x]); return [json.loads(x) for x in order[:2]]
def words(r): return set(re.findall(r"[a-z]{4,}", r))
def sel_rule(c):
    if not c: return []
    cnt = collections.Counter(json.dumps(g) for g, _ in c)
    uniq = []; 
    for g, r in c:
        if json.dumps(g) not in [json.dumps(u[0]) for u in uniq]: uniq.append((g, r))
    uniq.sort(key=lambda u: -cnt[json.dumps(u[0])])
    a1 = uniq[0]; rest = uniq[1:]
    if not rest: return [a1[0]]
    # prefer the alternative whose rule text overlaps least with attempt_1's rule
    def sim(u): w1, w2 = words(a1[1]), words(u[1]); return len(w1 & w2) / max(1, len(w1 | w2))
    rest.sort(key=lambda u: (-cnt[json.dumps(u[0])], sim(u)))
    rest2 = sorted(rest, key=lambda u: sim(u))
    return [a1[0], rest2[0][0]]
for name, fn in (("first two samples", lambda c: [g for g, _ in c][:2]), ("dedupe + vote", sel_vote), ("dedupe + vote, attempt_2 = most different rule", sel_rule)):
    s = sum(any(g == gt(o) for g in fn(pool(o))) for o in outs)
    print(f"  {name:48s} {s}/42")
print("  oracle (any of 3 correct)", sum(any(g == gt(o) for g, _ in pool(o)) for o in outs), "/42")
