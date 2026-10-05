#!/usr/bin/env python3
"""Score a direct_arm.py run against holdout30 solutions: outputs solved (attempt 1 / any attempt), tasks with every
test output solved, and token statistics from records.jsonl. usage: score_direct.py <run_dir> [<run_dir> ...]"""
import json
import statistics
import sys
from pathlib import Path

SOL = "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
sol = json.load(open(SOL))
n_out = sum(len(v) for v in sol.values())
for d in sys.argv[1:]:
    d = Path(d)
    sub = json.load(open(d / "submission.json")) if (d / "submission.json").is_file() else {}
    recs = [json.loads(l) for l in open(d / "records.jsonl")] if (d / "records.jsonl").is_file() else []
    top1 = anyk = tasks = 0
    for t, outs in sol.items():
        ok_task = True
        for j, want in enumerate(outs):
            row = (sub.get(t) or [{}] * len(outs))[j] if j < len(sub.get(t) or []) else {}
            atts = [row.get(k) for k in sorted(row) if k.startswith("attempt_")] if isinstance(row, dict) else []
            hit1 = bool(atts) and atts[0] == want
            hitk = any(a == want for a in atts)
            top1 += hit1; anyk += hitk; ok_task &= hitk
        tasks += ok_task
    ct = [(r.get("usage") or {}).get("completion_tokens") for r in recs if (r.get("usage") or {}).get("completion_tokens")]
    fins = {}
    for r in recs:
        fins[r.get("finish")] = fins.get(r.get("finish"), 0) + 1
    print(f"{d.name}: outputs top-1 {top1}/{n_out}, any-attempt {anyk}/{n_out}, full tasks {tasks}/{len(sol)} | "
          f"records {len(recs)}, tokens mean {statistics.mean(ct) if ct else 0:.0f} median "
          f"{statistics.median(ct) if ct else 0:.0f} total {sum(ct)} | tokens per top-1 solve "
          f"{(sum(ct) / top1 / 1e3) if top1 else float('inf'):.0f}k | finish {fins}")
