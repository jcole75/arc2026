#!/usr/bin/env python3
"""Score an input-copy control on an ARC holdout without producing predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def grid_shape(grid: Any) -> tuple[int, int] | None:
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list):
        return None
    width = len(grid[0])
    if width < 1 or any(not isinstance(row, list) or len(row) != width for row in grid):
        return None
    return len(grid), width


def cell_accuracy(prediction: Any, target: Any) -> float:
    if grid_shape(prediction) != grid_shape(target):
        return 0.0
    total = sum(len(row) for row in target)
    correct = sum(
        predicted == expected
        for predicted_row, target_row in zip(prediction, target)
        for predicted, expected in zip(predicted_row, target_row)
    )
    return correct / total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    challenges = load_object(args.challenges)
    solutions = load_object(args.solutions)
    if set(challenges) != set(solutions):
        raise ValueError("Challenge and solution task IDs differ")

    per_task: dict[str, Any] = {}
    shape_preserving_queries = 0
    total_queries = 0
    query_hits = 0
    fully_solved_tasks: list[str] = []
    for task_id in sorted(challenges):
        queries = challenges[task_id].get("test", [])
        targets = solutions[task_id]
        if len(queries) != len(targets):
            raise ValueError(f"{task_id}: query/solution count mismatch")
        accuracies = []
        hits = 0
        for query, target in zip(queries, targets):
            prediction = query["input"]
            same_shape = grid_shape(prediction) == grid_shape(target)
            shape_preserving_queries += int(same_shape)
            accuracy = cell_accuracy(prediction, target)
            accuracies.append(accuracy)
            hit = prediction == target
            hits += int(hit)
            query_hits += int(hit)
            total_queries += 1
        solved = bool(accuracies) and hits == len(accuracies)
        if solved:
            fully_solved_tasks.append(task_id)
        per_task[task_id] = {
            "queries": len(accuracies),
            "query_hits": hits,
            "fully_solved": solved,
            "mean_cell_accuracy": sum(accuracies) / len(accuracies),
        }

    payload = {
        "status": "verified_complete",
        "protocol": "copy each query input grid unchanged as the sole prediction",
        "challenges_sha256": sha256(args.challenges),
        "solutions_sha256": sha256(args.solutions),
        "task_count": len(per_task),
        "total_queries": total_queries,
        "shape_preserving_queries": shape_preserving_queries,
        "query_hits": query_hits,
        "fully_solved_tasks": fully_solved_tasks,
        "exact_task_score": float(len(fully_solved_tasks)),
        "mean_query_cell_accuracy": (
            sum(
                item["mean_cell_accuracy"] * item["queries"]
                for item in per_task.values()
            )
            / total_queries
        ),
        "macro_task_mean_cell_accuracy": (
            sum(item["mean_cell_accuracy"] for item in per_task.values()) / len(per_task)
        ),
        "per_task": per_task,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in payload.items() if key != "per_task"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
