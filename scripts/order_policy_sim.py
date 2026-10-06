#!/usr/bin/env python3
"""Which outputs should the 27B attempt first? Holdout30 simulation at a Kaggle-like token budget.

Per output: NVARC-93k top-2 (holdout30 TTT run) and KGMon top-1 score; six independent 27B first-attempt samples
(attempts 1 and 2 of three uncapped xhigh runs) with tokens and correctness. Each sample is one scenario. A policy
orders outputs; the 27B attempts them in order until the token budget (a fraction of all outputs' tokens in that
scenario) is spent. Merge = the notebook's rule: 27B answer replaces NVARC attempt 2 (fills holes).
"""
import json, sys, statistics as st
from collections import defaultdict

P, SOL, CH = sys.argv[1], sys.argv[2], sys.argv[3]
sol = json.load(open(SOL)); ch = json.load(open(CH))
nv = json.load(open(f"{P}/nvarc93k_sub.json"))
kg = {(r["task_id"], int(r["test_index"])): r.get("top1_score") for r in json.load(open(f"{P}/nvarc_kgmon_admission.json"))["scores"]}
runs = [(f"{P}/unc_sub.json", f"{P}/unc_rec.jsonl"), (f"{P}/dc/submission.json", f"{P}/dc/records.jsonl"),
        (f"{P}/ssm16/submission.json", f"{P}/ssm16/records.jsonl")]
ok = lambda g: isinstance(g, list) and g and g != [[0]]
outs = [(t, i) for t in sol for i in range(len(sol[t]))]
size = {t: len(json.dumps(ch[t])) for t in sol}
scen = []
for sub_f, rec_f in runs:
    s = json.load(open(sub_f)); tok = {}
    for r in map(json.loads, open(rec_f)):
        tok[(r["task"], r["test_index"], r["attempt"])] = (r.get("usage") or {}).get("completion_tokens", 0)
    for a in (1, 2):
        scen.append({o: (s[o[0]][o[1]].get(f"attempt_{a}"), tok.get((o[0], o[1], a), 90000)) for o in outs})


def nv_pair(o):
    r = nv[o[0]][o[1]]
    return [r.get("attempt_1"), r.get("attempt_2")]


def solved(o, b, covered):
    n1, n2 = nv_pair(o); truth = sol[o[0]][o[1]]
    if covered and ok(b):
        final = [n1 if ok(n1) else b, b if ok(n1) and b != n1 else (n2 if ok(n1) else (n2 if ok(n2) else None))]
        if not ok(n1):
            final = [b, n2 if ok(n2) and n2 != b else None]
    else:
        final = [n1, n2]
    return truth in [g for g in final if ok(g)]


empty = {o: not (ok(nv_pair(o)[0]) and ok(nv_pair(o)[1])) for o in outs}
ks = sorted(v for v in kg.values() if v is not None)
hi = ks[int(0.7 * len(ks))] if ks else 1e9


def loo_rates(sc, task):  # leave-one-task-out P(27B correct) and mean tokens by size tertile
    others = [o for o in outs if o[0] != task]
    cut = sorted(size[o[0]] for o in others); t1, t2 = cut[len(cut) // 3], cut[2 * len(cut) // 3]
    band = lambda t: 0 if size[t] <= t1 else (1 if size[t] <= t2 else 2)
    acc = defaultdict(list); tk = defaultdict(list)
    for o in others:
        g, n = sc[o]; acc[band(o[0])].append(g == sol[o[0]][o[1]]); tk[band(o[0])].append(n)
    return lambda t: (st.mean(acc[band(t)]), st.mean(tk[band(t)]))


policies = {
    "current: NVARC holes first, then smallest task": lambda o, sc: (not empty[o], size[o[0]], o),
    "smallest task first": lambda o, sc: (size[o[0]], o),
    "defer NVARC-confident (top 30% KGMon) to last": lambda o, sc: (not empty[o], (kg.get(o) or -1e9) >= hi, size[o[0]], o),
}


def ev_key(o, sc):
    p, n = loo_rates(sc, o[0])(o[0])
    pn = 0.0 if empty[o] else (0.54 if (kg.get(o) or -1e9) >= hi else 0.15)  # prior: KGMon top vs rest bands
    return (-(p * (1 - pn)) / max(n, 1), o)


policies["expected solves per token (leave-one-task-out)"] = ev_key
for frac in (0.3, 0.42, 0.55):
    print(f"budget = {frac:.0%} of all first-attempt tokens")
    for name, key in policies.items():
        res = []
        for sc in scen:
            budget = frac * sum(n for _, n in sc.values()); used = 0; cov = set()
            for o in sorted(outs, key=lambda o: key(o, sc)):
                if used + sc[o][1] > budget:
                    continue
                used += sc[o][1]; cov.add(o)
            res.append(sum(solved(o, sc[o][0], o in cov) for o in outs))
        print(f"  {name:50s} {st.mean(res):5.2f} / 50   (min {min(res)}, max {max(res)}, covered ~{len(cov)})")
print("NVARC alone:", sum(solved(o, None, False) for o in outs), "/ 50")
