#!/usr/bin/env python3
"""Choose the RL setup from the J5 eval arms (2026-10-20): prints shell assignments W=, KDDIR=, and writes the RL task list.
W   = the largest window in 4096/2048/1024 whose unpruned accuracy drop vs full attention is >= --min-drop (a gap the RL
      can try to close); 1024 if none qualifies.
KD  = the router-recovered mask with the best full-attention accuracy.
Tasks = calib tasks of capture's "rest" split with >= 1 correct base attempt (full attention) in J1.
usage: pick_rl_setup.py EVAL_DIR KD_DIR CAPTURE_DIR J1_CALIB_JSONL OUT_TASKS_JSON
"""
import json, os, sys
ev, kd, cap, j1, out = sys.argv[1:6]
MIN_DROP = 0.05   # 10-20: W=2048 (-6.6 points, p 0.001) is the realistic aggressive window; 1024 (-14.5) is too far
acc = lambda d: (lambda r: sum(x["correct"] for x in r) / max(1, len(r)))([json.loads(l) for l in open(f"{ev}/{d}/evalcand.jsonl")])
base = acc("base"); W = 1024
for w in (4096, 2048, 1024):
    if os.path.exists(f"{ev}/base_rswa{w}/DONE") and base - acc(f"base_rswa{w}") >= MIN_DROP:
        W = w; break
cands = [d for d in os.listdir(ev) if d.startswith("kd_") and os.path.exists(f"{ev}/{d}/DONE")]
best = max(cands, key=acc)
rest = set(json.load(open(f"{cap}/split.json"))["rest"])
ok = {}
for l in open(j1):
    r = json.loads(l)
    if r["task"] in rest:
        ok[r["task"]] = ok.get(r["task"], False) or r["correct"]
tasks = sorted(t for t, v in ok.items() if v)
json.dump(tasks, open(out, "w"))
print(f"W={W}; KDDIR={kd}/{best[3:]}; BASEACC={base:.3f}; KDACC={acc(best):.3f}; NTASKS={len(tasks)}")
