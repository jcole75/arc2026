#!/usr/bin/env python3
"""Compare one eval120 attempt-1 arm against the v0.29 full-attention Kaggle-sampling baseline (holdout30 + eval90 arms).
usage: analyze_arm.py ARM_DIR_LOCAL BASE_HOLDOUT_DIR BASE_EVAL90_DIR"""
import json, random, statistics as st, sys
arm, b1, b2 = sys.argv[1:4]
sol = json.load(open('/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json'))
c = json.load(open(arm + '/submission.json'))
ct = {(r['task'], r['test_index']): (r.get('usage') or {}).get('completion_tokens', 0) for r in map(json.loads, open(arm + '/records.jsonl')) if r.get('usage')}
base, bt = {}, {}
for d in (b1, b2):
    s = json.load(open(d + '/submission.json')); base.update(s)
    for r in map(json.loads, open(d + '/records.jsonl')):
        if r['attempt'] == 1 and r.get('usage'): bt[(r['task'], r['test_index'])] = r['usage']['completion_tokens']
ok = lambda S, t, i: t in S and i < len(S[t]) and S[t][i].get('attempt_1') == sol[t][i]
outs = list(bt); k = [o for o in outs if o in ct]
cs = sum(ok(c, t, i) for t, i in outs); bs = sum(ok(base, t, i) for t, i in outs)
CT = sum(ct.get(o, 0) for o in outs); BT = sum(bt[o] for o in outs)
tasks = sorted({t for t, _ in outs}); random.seed(0); D = []; R = []
for _ in range(4000):
    smp = [random.choice(tasks) for _ in tasks]; O = [o for tk in smp for o in outs if o[0] == tk]
    D.append(sum(ok(c, t, i) for t, i in O) - sum(ok(base, t, i) for t, i in O))
    kk = [o for o in O if o in ct]; R.append(sum(ct[o] for o in kk) / max(1, sum(bt[o] for o in kk)))
D.sort(); R.sort()
print(f"{arm.split('/')[-1]}: {cs}/172 solved, {CT/1e6:.2f}M tokens ({CT/max(cs,1)/1e3:.0f}k/solve) | base {bs}/172, {BT/1e6:.2f}M ({BT/max(bs,1)/1e3:.0f}k/solve)")
print(f"  solves diff {cs-bs:+d} (95% CI {D[100]:+d}..{D[3900]:+d}); paired token ratio {sum(ct[o] for o in k)/sum(bt[o] for o in k):.3f} (95% CI {R[100]:.3f}..{R[3900]:.3f}); solves/token ratio {(cs/CT)/(bs/BT):.3f}")
for lo, hi, lab in ((0, 30000, '<30k'), (30000, 60000, '30-60k'), (60000, 90000, '60-90k'), (90000, 10**9, '>90k')):
    g = [o for o in k if lo <= bt[o] < hi]
    if g: print(f"  full-attn {lab:7s} n={len(g):3d} ratio {sum(ct[o] for o in g)/sum(bt[o] for o in g):.2f}")
