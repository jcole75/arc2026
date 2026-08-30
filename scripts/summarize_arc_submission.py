#!/usr/bin/env python3
"""Score an ARC submission with exact, shape, and dense per-query metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _shape(grid: Any) -> list[int] | None:
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) for row in grid):
        return None
    widths = {len(row) for row in grid}
    if len(widths) != 1:
        return None
    return [len(grid), next(iter(widths))]


def _dense_accuracy(prediction: Any, gold: list[list[int]]) -> float:
    pred_shape = _shape(prediction)
    if pred_shape is None:
        return 0.0
    overlap_rows = min(pred_shape[0], len(gold))
    overlap_cols = min(pred_shape[1], len(gold[0]))
    correct = sum(
        prediction[row][col] == gold[row][col]
        for row in range(overlap_rows)
        for col in range(overlap_cols)
    )
    return correct / (len(gold) * len(gold[0]))


def summarize(submission: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    items = []
    for task_id, task_outputs in submission.items():
        for test_index, attempts in enumerate(task_outputs):
            gold = solutions[task_id][test_index]
            gold_shape = _shape(gold)
            scored_attempts = []
            for name in sorted(attempts):
                prediction = attempts[name]
                scored_attempts.append(
                    {
                        "attempt": name,
                        "shape": _shape(prediction),
                        "shape_match": _shape(prediction) == gold_shape,
                        "dense_accuracy": _dense_accuracy(prediction, gold),
                        "exact": prediction == gold,
                    }
                )
            items.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "gold_shape": gold_shape,
                    "exact_any": any(attempt["exact"] for attempt in scored_attempts),
                    "shape_match_any": any(attempt["shape_match"] for attempt in scored_attempts),
                    "best_dense_accuracy": max(
                        (attempt["dense_accuracy"] for attempt in scored_attempts), default=0.0
                    ),
                    "attempts": scored_attempts,
                }
            )

    task_ids = sorted({item["task_id"] for item in items})
    exact_tasks = sum(
        all(item["exact_any"] for item in items if item["task_id"] == task_id)
        for task_id in task_ids
    )
    return {
        "tasks": len(task_ids),
        "task_exact": exact_tasks,
        "task_accuracy": exact_tasks / len(task_ids) if task_ids else 0.0,
        "queries": len(items),
        "query_exact": sum(item["exact_any"] for item in items),
        "query_shape_match": sum(item["shape_match_any"] for item in items),
        "mean_best_dense_accuracy": (
            sum(item["best_dense_accuracy"] for item in items) / len(items) if items else 0.0
        ),
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(json.loads(args.submission.read_text()), json.loads(args.solutions.read_text()))
    report["submission"] = str(args.submission)
    report["solutions"] = str(args.solutions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "items"}, indent=2))


if __name__ == "__main__":
    main()
