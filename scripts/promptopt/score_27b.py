#!/usr/bin/env python3
"""Paired 27B comparison of direct_arm.py runs (--save-traces) on the outputs the candidate run finished: attempt-1
solves from the saved trace content, generated tokens from records.jsonl completion_tokens.
usage: score_27b.py CANDIDATE_DIR BASELINE_DIR [BASELINE_DIR ...] [--tasks ids.json]  (--tasks: also report the baselines
       on those tasks, finished or not)
"""
import glob, gzip, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from direct_arm import parse_grid  # noqa: E402

SOL = json.load(open(os.path.join(ROOT, "data/arc-agi-2_evaluation_solutions.json")))


def load(d):
    tok = {}
    for r in map(json.loads, open(os.path.join(d, "records.jsonl"))):
        if r.get("attempt", 1) == 1 and r.get("usage"):
            tok[(r["task"], r["test_index"])] = r["usage"]["completion_tokens"]
    ok = {}
    for p in glob.glob(os.path.join(d, "traces", "*_a1.json.gz")):
        t = json.load(gzip.open(p, "rt"))
        ok[(t["task"], t["test_index"])] = parse_grid(t.get("content") or "") == SOL[t["task"]][t["test_index"]]
    return {k: (ok.get(k, False), tok[k]) for k in tok}


TASKS = None
if "--tasks" in sys.argv:
    i = sys.argv.index("--tasks"); TASKS = set(json.load(open(sys.argv[i + 1]))); del sys.argv[i:i + 2]
cand = load(sys.argv[1])
runs = [(os.path.basename(d.rstrip("/")), load(d)) for d in sys.argv[2:]]
if TASKS:
    for name, R in runs:
        ks = [k for k in R if k[0] in TASKS]
        print(f"{name} on the {len(TASKS)} tasks: {sum(R[k][0] for k in ks)}/{len(ks)} at {sum(R[k][1] for k in ks):,} tokens")
keys = sorted(k for k in cand if all(k in R for _, R in runs))
print(f"{len(cand)} candidate outputs finished; {len(keys)} shared with every baseline")
print(f"{'run':70s}{'solved':>7s}{'tokens':>12s}{'ratio':>7s}")
ct = sum(cand[k][1] for k in keys)
print(f"{os.path.basename(sys.argv[1].rstrip('/')):70s}{sum(cand[k][0] for k in keys):7d}{ct:12,d}{'':>7s}")
for name, R in runs:
    bt = sum(R[k][1] for k in keys)
    print(f"{name:70s}{sum(R[k][0] for k in keys):7d}{bt:12,d}{ct / bt:7.3f}")
