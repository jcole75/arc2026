"""
Author: Claude Opus 5.5
Date: 06-October-2026
PURPOSE: Numbers for one finished ARC-2 research-loop experiment (arc2/arena), so the judging agent
    reads tallies instead of computing them. Reads results/<id>.jsonl (codeagent_eval.py lines) and
    writes results/<id>.summary.json: puzzles, task score (multi-test puzzles count fractionally),
    accepted programs, precision of accepted, programs right but not accepted, mean tokens and
    seconds per test input, the solved puzzle ids, and, with --vs <other id>, puzzles gained and lost
    against that experiment on the puzzles both ran.
    Run: python3 arc2/arena/summarize.py <id> [--vs <other id>]
SRP/DRY check: Pass - tallies only; the eval itself is arc2/codeagent/codeagent_eval.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def load(i: str) -> list[dict]:
    p = R / f"{i}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def per_task(rows: list[dict]) -> dict[str, float]:
    t: dict[str, list] = {}
    for r in rows:
        t.setdefault(r["task"], []).append(bool(r["correct"]))
    return {k: sum(v) / len(v) for k, v in t.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--vs", default="")
    a = ap.parse_args()
    rows = load(a.id)
    pt = per_task(rows)
    acc = [r for r in rows if r["accepted"]]
    s = {"id": a.id, "puzzles": len(pt), "test_inputs": len(rows),
         "task_score": round(sum(pt.values()), 2),
         "accepted": len(acc), "accepted_correct": sum(r["correct"] for r in acc),
         "precision_of_accepted": round(sum(r["correct"] for r in acc) / len(acc), 3) if acc else None,
         "right_but_not_accepted": sum(r.get("last_code_correct", False) and not r["accepted"] for r in rows),
         "errors": sum("error" in r for r in rows),
         "mean_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows))),
         "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows))),
         "solved": sorted(k for k, v in pt.items() if v > 0)}
    if a.vs:
        other = per_task(load(a.vs))
        both = set(pt) & set(other)
        s["vs"] = {"other": a.vs, "puzzles_in_both": len(both),
                   "gained": sorted(k for k in both if pt[k] > other[k]),
                   "lost": sorted(k for k in both if pt[k] < other[k])}
    (R / f"{a.id}.summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s))


if __name__ == "__main__":
    main()
