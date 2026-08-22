#!/usr/bin/env python3
"""Build holdout30 TTT suites, optionally padded from ARC-2 eval 120."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"{path} must be a non-empty JSON object")
    return payload


def extra_eval_ids(holdout_ids: list[str], eval_ids: list[str]) -> list[str]:
    holdout = set(holdout_ids)
    return [task_id for task_id in eval_ids if task_id not in holdout]


def select_ttt_ids(
    holdout_ids: list[str],
    eval_ids: list[str],
    extra_count: int,
) -> list[str]:
    if extra_count < 0:
        raise ValueError("extra_count must be non-negative")
    extras = extra_eval_ids(holdout_ids, eval_ids)
    if extra_count > len(extras):
        raise ValueError(f"need {extra_count} extras, only {len(extras)} available")
    return list(holdout_ids) + extras[:extra_count]


def write_subset(
    source: dict[str, Any],
    task_ids: list[str],
    destination: Path,
) -> None:
    missing = [task_id for task_id in task_ids if task_id not in source]
    if missing:
        raise KeyError(f"missing task ids: {missing[:5]}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    selected = {task_id: source[task_id] for task_id in task_ids}
    destination.write_text(json.dumps(selected), encoding="utf-8")


def score_holdout_only(
    submission: dict[str, Any],
    solutions: dict[str, Any],
    holdout_ids: list[str],
) -> dict[str, Any]:
    from kaggle_drm_runner import score_submission

    holdout_submission = {task_id: submission[task_id] for task_id in holdout_ids if task_id in submission}
    holdout_solutions = {task_id: solutions[task_id] for task_id in holdout_ids}
    missing = [task_id for task_id in holdout_ids if task_id not in holdout_submission]
    if missing:
        raise KeyError(f"submission missing holdout tasks: {missing[:5]}")
    report = score_submission(holdout_submission, holdout_solutions)
    report["holdout_task_count"] = len(holdout_ids)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-challenges", type=Path, required=True)
    parser.add_argument("--holdout-solutions", type=Path, required=True)
    parser.add_argument("--eval-challenges", type=Path, required=True)
    parser.add_argument("--eval-solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extra-count", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--score-submission", type=Path)
    parser.add_argument("--score-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    holdout = load_json(args.holdout_challenges)
    holdout_solutions = load_json(args.holdout_solutions)
    evaluation = load_json(args.eval_challenges)
    eval_solutions = load_json(args.eval_solutions)
    holdout_ids = list(holdout)
    ttt_ids = select_ttt_ids(holdout_ids, list(evaluation), args.extra_count)
    combined_challenges = {**evaluation, **holdout}
    combined_solutions = {**eval_solutions, **holdout_solutions}
    suite_dir = args.output_dir / args.label
    challenges_path = suite_dir / "challenges.json"
    solutions_path = suite_dir / "solutions.json"
    write_subset(combined_challenges, ttt_ids, challenges_path)
    write_subset(combined_solutions, ttt_ids, solutions_path)
    manifest = {
        "label": args.label,
        "holdout_ids": holdout_ids,
        "ttt_ids": ttt_ids,
        "extra_ids": ttt_ids[len(holdout_ids) :],
        "extra_count": args.extra_count,
        "challenges_path": str(challenges_path),
        "solutions_path": str(solutions_path),
    }
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if args.score_submission is not None:
        submission = load_json(args.score_submission)
        report = score_holdout_only(submission, holdout_solutions, holdout_ids)
        output = args.score_output or (suite_dir / "holdout_score_report.json")
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"holdout top2_queries={report['top_2_query_hits']}/{report['query_count']} "
            f"top2_tasks={report['top_2_task_hits']}/{report['task_count']}"
        )


if __name__ == "__main__":
    main()
