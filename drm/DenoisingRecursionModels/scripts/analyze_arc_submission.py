#!/usr/bin/env python3
"""Measure shape and aligned-cell quality of an ARC top-two submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _task_id(name: str) -> str:
    return name.split("::", 1)[-1]


def _expected_queries(solution: Any, *, task_id: str) -> list[Any]:
    """Accept either ARC solution lists or evaluation puzzle dictionaries."""

    if isinstance(solution, list):
        return solution
    if isinstance(solution, dict) and isinstance(solution.get("test"), list):
        outputs = []
        for index, query in enumerate(solution["test"]):
            if not isinstance(query, dict) or "output" not in query:
                raise ValueError(f"{task_id} test query {index} has no output")
            outputs.append(query["output"])
        return outputs
    raise ValueError(f"unsupported solution format for {task_id}")


def _summarize_rows(
    rows: list[dict[str, Any]],
    *,
    full_canvas_shape: tuple[int, int],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("submission analysis requires at least one query")
    count = len(rows)
    canvas = list(full_canvas_shape)
    return {
        "query_count": count,
        "attempt_1_shape_accuracy": sum(
            row["attempts"][0]["shape_correct"] for row in rows
        )
        / count,
        "attempt_2_shape_accuracy": sum(
            row["attempts"][1]["shape_correct"] for row in rows
        )
        / count,
        "top2_shape_coverage": sum(row["any_shape_correct"] for row in rows)
        / count,
        "top2_exact": sum(row["any_exact"] for row in rows) / count,
        "mean_best_aligned_cell_accuracy": sum(
            row["best_aligned_cell_accuracy"] for row in rows
        )
        / count,
        "target_full_canvas_fraction": sum(
            row["target_shape"] == canvas for row in rows
        )
        / count,
        "attempt_1_full_canvas_fraction": sum(
            row["attempts"][0]["shape"] == canvas for row in rows
        )
        / count,
        "attempt_2_full_canvas_fraction": sum(
            row["attempts"][1]["shape"] == canvas for row in rows
        )
        / count,
    }


def analyze(
    submission: dict[str, Any],
    solutions: dict[str, Any],
    rule_classes: dict[str, int] | None = None,
    *,
    full_canvas_shape: tuple[int, int] = (30, 30),
) -> dict[str, Any]:
    rows = []
    for submitted_name, query_attempts in submission.items():
        task_id = _task_id(submitted_name)
        task_group = submitted_name.split("::", 1)[0] if "::" in submitted_name else "all"
        solution_key = submitted_name if submitted_name in solutions else task_id
        if solution_key not in solutions:
            raise KeyError(
                f"no solution for {submitted_name!r} or stripped task ID {task_id!r}"
            )
        expected_queries = _expected_queries(
            solutions[solution_key], task_id=task_id
        )
        if len(query_attempts) != len(expected_queries):
            raise ValueError(f"{task_id} query count mismatch")
        for query_index, (attempts, expected) in enumerate(
            zip(query_attempts, expected_queries, strict=True)
        ):
            target = np.asarray(expected)
            attempt_rows = []
            for key in ("attempt_1", "attempt_2"):
                prediction = np.asarray(attempts[key])
                shape_correct = prediction.shape == target.shape
                cell_accuracy = (
                    float(np.mean(prediction == target)) if shape_correct else 0.0
                )
                attempt_rows.append(
                    {
                        "attempt": key,
                        "shape": list(prediction.shape),
                        "shape_correct": shape_correct,
                        "cell_accuracy": cell_accuracy,
                        "exact": bool(shape_correct and np.array_equal(prediction, target)),
                    }
                )
            rows.append(
                {
                    "task_id": task_id,
                    "task_group": task_group,
                    "query_index": query_index,
                    "target_shape": list(target.shape),
                    "rule_class": (
                        rule_classes.get(task_id) if rule_classes is not None else None
                    ),
                    "attempts": attempt_rows,
                    "any_shape_correct": any(row["shape_correct"] for row in attempt_rows),
                    "best_aligned_cell_accuracy": max(
                        row["cell_accuracy"] for row in attempt_rows
                    ),
                    "any_exact": any(row["exact"] for row in attempt_rows),
                }
            )

    summary = _summarize_rows(rows, full_canvas_shape=full_canvas_shape)
    groups = {}
    for group in sorted({row["task_group"] for row in rows}):
        groups[group] = _summarize_rows(
            [row for row in rows if row["task_group"] == group],
            full_canvas_shape=full_canvas_shape,
        )
    return {
        "format_version": 1,
        "full_canvas_shape": list(full_canvas_shape),
        **summary,
        "groups": groups,
        "rows": rows,
    }


def main() -> int:
    args = _args()
    submission = json.loads(args.submission.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    rule_classes = None
    if args.manifest is not None:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        rule_classes = {
            row["task_id"]: int(row["rule_class"])
            for row in manifest["selected_task_stats"]
        }
    report = analyze(submission, solutions, rule_classes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
