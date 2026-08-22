#!/usr/bin/env python3
"""Official holdout-30 score: 1 point per task, split across its test items."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path


DEFAULT_SOLUTIONS = Path(
    "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/"
    "arc-agi-2_evaluation_holdout30_solutions.json"
)
DEFAULT_CHALLENGES = Path(
    "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/"
    "arc-agi-2_evaluation_holdout30_challenges.json"
)


def official_score(
    submission: dict,
    solutions: dict,
    task_ids: list[str],
) -> dict:
    total = Fraction(0)
    parts: list[dict] = []
    for task_id in task_ids:
        golds = solutions[task_id]
        rows = submission[task_id]
        hits = 0
        for index, gold in enumerate(golds):
            row = rows[index]
            if row["attempt_1"] == gold or row["attempt_2"] == gold:
                hits += 1
        credit = Fraction(hits, len(golds))
        total += credit
        if hits:
            parts.append(
                {
                    "task_id": task_id,
                    "hits": hits,
                    "queries": len(golds),
                    "credit": float(credit),
                }
            )
    return {
        "points": float(total),
        "points_fraction": str(total),
        "out_of": len(task_ids),
        "official": float(total) / len(task_ids),
        "parts": parts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    submission = json.loads(args.submission.read_text())
    solutions = json.loads(args.solutions.read_text())
    task_ids = list(json.loads(args.challenges.read_text()))
    report = official_score(submission, solutions, task_ids)
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(
        f"official {report['points']:.4f}/{report['out_of']} "
        f"({report['official']:.2%}) {report['points_fraction']}"
    )
    for part in report["parts"]:
        print(f"  {part['task_id']} {part['hits']}/{part['queries']}")


if __name__ == "__main__":
    main()
