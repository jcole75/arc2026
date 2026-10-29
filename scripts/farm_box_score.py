#!/usr/bin/env python3
"""Score idea-farm box batches (fnx_acc variants runs; Lattice 10-28) with the farm scorer.

Each box runs every arm (baseline, 000 = do-nothing, idea arms) concurrently on its own tasks with one shared seed, so
one task = one block holding every arm. For every arm and every target output the answer comes from the arm's
submission.json (attempt_1 / attempt_2, already in the original grid frame); an output with no submission entry is
scored incorrect with status "missing". Usage tokens are summed over the arm's records.jsonl.

Usage: farm_box_score.py BOX_DIR [BOX_DIR ...] [--solutions data/arc-agi-2_training_solutions.json] [--json out.json]
Each BOX_DIR is a downloaded box (any depth holding direct/v_<arm>/submission.json); its targets come from the job's
h_farm_b<N>_targets.json named in BOX_DIR's run.log env, or --targets per box (same order as BOX_DIR).
"""
import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import farm_scorer  # noqa: E402

JOB = Path(__file__).resolve().parents[1] / "flashnext_vllm/jobs/fnx_acc/farm"


def box_rows(box, targets, solutions, seed):
    rows, usage = [], collections.Counter()
    subs = sorted(glob.glob(f"{box}/**/direct/v_*/submission.json", recursive=True))
    arms = {Path(p).parent.name[2:]: Path(p).parent for p in subs}
    for arm, d in arms.items():
        sub = json.loads((d / "submission.json").read_text())
        for line in (d / "records.jsonl").read_text().splitlines() if (d / "records.jsonl").exists() else []:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            usage[arm] += ((r.get("usage") or {}).get("completion_tokens") or 0)
        counts = collections.Counter(t for t, _ in targets)
        for t, j in targets:
            truth = solutions[t][j]
            entry = (sub.get(t) or [None] * (j + 1))
            entry = entry[j] if j < len(entry) else None
            a1, a2 = (entry or {}).get("attempt_1"), (entry or {}).get("attempt_2")
            ok = (a1 is not None and a1 == truth) or (a2 is not None and a2 == truth)
            rows.append({"block_id": f"{t}:{seed}", "arm": arm, "task_id": t, "test_index": j, "correct": ok,
                         "status": "ok" if entry else "missing", "n_outputs": counts[t], "retry_index": 0})
    return rows, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boxes", nargs="+")
    ap.add_argument("--targets", nargs="*", help="targets file per box (default h_farm_b<i>_targets.json in order)")
    ap.add_argument("--solutions", default=str(Path(__file__).resolve().parents[1] / "data/arc-agi-2_training_solutions.json"))
    ap.add_argument("--seed", default="20261028")
    ap.add_argument("--json")
    ap.add_argument("--baseline", default="baseline", help="arm the others are paired against")
    a = ap.parse_args()
    solutions = json.load(open(a.solutions))
    tfiles = a.targets or [str(JOB / f"h_farm_b{i + 1}_targets.json") for i in range(len(a.boxes))]
    rows, usage = [], collections.Counter()
    for box, tf in zip(a.boxes, tfiles):
        r, u = box_rows(box, json.load(open(tf)), solutions, a.seed)
        rows += r
        usage.update(u)
    rep = farm_scorer.score(rows, baseline=a.baseline, noop="000")
    per_arm = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        per_arm[r["arm"]][0] += r["correct"]
        per_arm[r["arm"]][1] += 1
    print(f"{'arm':10s} {'correct':>9s} {'tokens(M)':>9s} {'blocks':>6s} {'diff':>7s} {'W/T/L':>9s} {'pct':>6s} verdict")
    for arm in sorted(per_arm, key=lambda x: (x != a.baseline, -per_arm[x][0])):
        c, n = per_arm[arm]
        s = rep["arms"].get(arm, {})
        wtl = f"{s.get('wins', '')}/{s.get('ties', '')}/{s.get('losses', '')}" if s else ""
        print(f"{arm:10s} {c:4d}/{n:<4d} {usage[arm] / 1e6:9.1f} {s.get('blocks', ''):>6} {str(s.get('mean_diff', '')):>7s} "
              f"{wtl:>9s} {str(s.get('percentile', '')):>6s} {s.get('verdict', '')}")
    if rep.get("calibration_warning"):
        print("WARNING: do-nothing arm outside its calibration band")
    if a.json:
        Path(a.json).write_text(json.dumps({"report": rep, "per_arm": per_arm, "usage": usage}, indent=1) + "\n")


if __name__ == "__main__":
    main()
