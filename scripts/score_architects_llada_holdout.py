#!/usr/bin/env python3
"""Offline scorer for the challenges-only LLaDA holdout generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    submission = load(args.submission)
    solutions = load(args.solutions)
    plan = load(args.plan)
    task_spec = plan.get("panel") or plan.get("evaluation") or {}
    task_ids = [str(value) for value in task_spec.get("task_ids") or []]
    if not task_ids:
        raise SystemExit("plan has no panel/evaluation task IDs")
    points_top1 = 0.0
    points_top2 = 0.0
    query_hits_top1 = 0
    query_hits_top2 = 0
    query_count = 0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    tasks = []
    for task_id in task_ids:
        predicted = submission[task_id]
        gold = solutions[task_id]
        if len(predicted) != len(gold):
            raise SystemExit(f"query count drift for {task_id}")
        hits_top1 = [row.get("attempt_1") == answer for row, answer in zip(predicted, gold, strict=True)]
        hits_top2 = [
            top1_hit or row.get("attempt_2") == answer
            for row, answer, top1_hit in zip(predicted, gold, hits_top1, strict=True)
        ]
        point_top1 = sum(hits_top1) / len(hits_top1)
        point_top2 = sum(hits_top2) / len(hits_top2)
        points_top1 += point_top1
        points_top2 += point_top2
        query_hits_top1 += sum(hits_top1)
        query_hits_top2 += sum(hits_top2)
        query_count += len(hits_top2)
        if all(hits_top1):
            exact_top1.append(task_id)
        if all(hits_top2):
            exact_top2.append(task_id)
        tasks.append(
            {
                "task_id": task_id,
                "top1_points": point_top1,
                "top2_points": point_top2,
                "query_top1": sum(hits_top1),
                "query_top2": sum(hits_top2),
                "query_count": len(hits_top2),
            }
        )
    payload = {
        "status": "passed",
        "protocol": "architects-llada-holdout-offline-score-v2",
        "query_labels_used_for_training": False,
        "official_top1_points": points_top1,
        "official_top2_points": points_top2,
        "query_hits_top1": query_hits_top1,
        "query_hits_top2": query_hits_top2,
        "query_count": query_count,
        "fully_solved_tasks_top1": len(exact_top1),
        "fully_solved_tasks_top2": len(exact_top2),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "tasks": tasks,
        "promote": len(exact_top2) >= 1 or points_top2 >= 1.0,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "official_top1_points",
                    "official_top2_points",
                    "fully_solved_tasks_top2",
                    "promote",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
