#!/usr/bin/env python3
"""Score a downloaded fnx_dev40 run locally (solutions never go to the box).

Usage: score_dev40.py SUBMISSION.json [--targets dev40.json] [--solutions arc-agi-2_evaluation_solutions.json]
Prints exact matches over the 40 dev40 outputs (attempt_1 or attempt_2 equal to the solution grid), as Jack counts.
"""
import argparse
import json
from pathlib import Path

JACK = Path(r"D:\codex-work\arc2026")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--targets", type=Path, default=JACK / "data/dev_slices/dev40_eval120_armE_20261013.json")
    ap.add_argument("--solutions", type=Path, default=JACK / "data/arc-agi-2_evaluation_solutions.json")
    a = ap.parse_args(argv)
    sub = json.loads(a.submission.read_text())
    sol = json.loads(a.solutions.read_text())
    targets = json.loads(a.targets.read_text())
    hits, rows = 0, []
    for task, j in targets:
        want = sol[task][j]
        got = (sub.get(task) or [{}] * (j + 1))[j] if task in sub and j < len(sub[task]) else {}
        ok = any(got.get(k) == want for k in ("attempt_1", "attempt_2"))
        hits += ok
        rows.append((task, j, ok))
    print(f"dev40 exact: {hits}/{len(targets)}")
    print("hits:", [f"{t}:{j}" for t, j, ok in rows if ok])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
