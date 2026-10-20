"""
Author: Claude Opus 5.5 Max
Date: 15-October-2026
PURPOSE: Pull every piece of human judgement ARC-Explainer (arc.markbarney.net) holds about ARC puzzles and
    turn it into one file the ARC-2 work can use. Two kinds exist, and only two (checked 15-Oct-2026 against
    the live site's feedback stats, its model list and the database schema):
      * votes: a person marked a model's explanation of a puzzle helpful or not helpful, often with a short
        comment. Each is joined to the explanation it judged (rule description, solving strategy, hints, and
        whether the model's predicted grid was right).
      * solutions: a person wrote their own explanation of a puzzle (the site's "solutions" feature).
    Each output row says which local dataset folders hold the puzzle (training/evaluation are ARC-1,
    training2/evaluation2 are ARC-2; one puzzle can sit in several), so ARC-2 rows can be picked out.
    Read-only against the site's public API. Raw downloads and the prepared file go to the SSD.
    Run: python3 -m arc2.synth.explainer_human --puzzles ~/GitHub/arc-explainer/data \
             --out "/Volumes/Samsung 9100 SSD/kaggle/arc2-refs/arc-explainer-human"
SRP/DRY check: Pass - data preparation only. lookalikes.py prepares NVIDIA's synthetic puzzles; nothing else
    reads ARC-Explainer's feedback tables.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

SITE = "https://arc.markbarney.net"
SETS = ("training", "evaluation", "training2", "evaluation2")


def _get(path: str) -> dict:
    with urlopen(SITE + path, timeout=60) as r:
        return json.load(r)


def puzzle_sets(root: Path) -> dict[str, list[str]]:
    where = defaultdict(list)
    for s in SETS:
        for f in (root / s).glob("*.json"):
            where[f.stem].append(s)
    return where


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--puzzles", type=Path, required=True, help="arc-explainer's data/ folder (puzzle id -> set).")
    p.add_argument("--out", type=Path, required=True, help="Output folder (on the SSD).")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    where = puzzle_sets(a.puzzles)

    # The feedback list joins each vote to its explanation's model, so it holds votes only; human-written
    # solutions have no explanation and come from the per-puzzle endpoint instead.
    votes = _get("/api/feedback?limit=100000")["data"]
    (a.out / "feedback_all_raw.json").write_text(json.dumps(votes))
    stats = _get("/api/feedback/stats")["data"]

    ids = sorted({v["explanationId"] for v in votes if v.get("explanationId")})
    with ThreadPoolExecutor(8) as pool:
        expl = dict(zip(ids, pool.map(lambda i: _get(f"/api/explanations/{i}")["data"], ids)))
        sols = dict(zip(where, pool.map(lambda pid: _get(f"/api/puzzles/{pid}/solutions").get("data") or [], where)))

    by_expl = defaultdict(list)
    for v in votes:
        by_expl[v.get("explanationId")].append(v)

    rows = []
    for eid, vs in by_expl.items():
        e = expl.get(eid) or {}
        pid = e.get("puzzleId") or vs[0].get("puzzleId")
        correct = e.get("multiTestAllCorrect")
        rows.append({
            "kind": "vote",
            "puzzle_id": pid,
            "sets": where.get(pid, []),
            "explanation_id": eid,
            "model": e.get("modelName"),
            "pattern_description": e.get("patternDescription"),
            "solving_strategy": e.get("solvingStrategy"),
            "hints": e.get("hints") or [],
            "prediction_correct": correct if correct is not None else e.get("isPredictionCorrect"),
            "helpful": sum(v["feedbackType"] == "helpful" for v in vs),
            "not_helpful": sum(v["feedbackType"] == "not_helpful" for v in vs),
            "comments": [v["comment"].strip() for v in vs if (v.get("comment") or "").strip()],
        })
    for pid, ss in sols.items():
        for s in ss:
            rows.append({
                "kind": "human_solution",
                "puzzle_id": pid,
                "sets": where.get(pid, []),
                "text": s.get("comment"),
                "helpful": int(s.get("helpful_count") or 0),
                "not_helpful": int(s.get("not_helpful_count") or 0),
            })

    with (a.out / "arc_explainer_human.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    arc2 = [r for r in rows if {"training2", "evaluation2"} & set(r["sets"])]
    summary = {
        "site_feedback_total": stats.get("totalFeedback"),
        "votes": len(votes),
        "voted_explanations": len(by_expl),
        "human_solutions": sum(r["kind"] == "human_solution" for r in rows),
        "rows": len(rows),
        "arc2_rows": len(arc2),
        "arc2_eval_puzzles": len({r["puzzle_id"] for r in arc2 if "evaluation2" in r["sets"]}),
        "arc2_puzzles": len({r["puzzle_id"] for r in arc2}),
        "arc2_judged_right_and_correct": sum(
            r["kind"] == "vote" and r["helpful"] > r["not_helpful"] and r["prediction_correct"] is True for r in arc2),
        "arc2_judged_wrong": sum(r["kind"] == "vote" and r["not_helpful"] > r["helpful"] for r in arc2),
        "rows_by_set": Counter(s for r in rows for s in r["sets"] or ["unknown"]),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
