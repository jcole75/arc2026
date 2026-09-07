#!/usr/bin/env python3
"""Score a generated attempt_2 against the actual production primary.

The second-attempt experiments preserve an older frozen attempt_1 for matched
reproducibility.  That control is not necessarily the strongest production
primary.  This host-side audit reconstructs the immutable production primary
from its per-task submissions and measures whether the new attempt_2 adds any
coverage to the candidate bank that would actually be deployed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


Grid = list[list[int]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _score(
    submission: dict[str, list[dict[str, Grid]]],
    solutions: dict[str, list[Grid]],
    task_ids: list[str],
) -> dict[str, Any]:
    points = 0.0
    query_top1 = 0
    query_top2 = 0
    exact_top1: list[str] = []
    exact_top2: list[str] = []
    tasks: list[dict[str, Any]] = []
    for task_id in task_ids:
        rows = submission[task_id]
        gold_rows = solutions[task_id]
        if len(rows) != len(gold_rows):
            raise ValueError(f"query count mismatch for {task_id}")
        task_top1 = 0
        task_top2 = 0
        for row, gold in zip(rows, gold_rows, strict=True):
            top1 = row.get("attempt_1") == gold
            top2 = top1 or row.get("attempt_2") == gold
            task_top1 += int(top1)
            task_top2 += int(top2)
        task_points = task_top2 / len(gold_rows)
        points += task_points
        query_top1 += task_top1
        query_top2 += task_top2
        if task_top1 == len(gold_rows):
            exact_top1.append(task_id)
        if task_top2 == len(gold_rows):
            exact_top2.append(task_id)
        tasks.append(
            {
                "task_id": task_id,
                "queries": len(gold_rows),
                "query_top1": task_top1,
                "query_top2": task_top2,
                "top1_points": task_top1 / len(gold_rows),
                "top2_points": task_points,
            }
        )
    return {
        "official_top1_points": sum(row["top1_points"] for row in tasks),
        "official_top2_points": points,
        "fully_solved_tasks_top1": len(exact_top1),
        "fully_solved_tasks_top2": len(exact_top2),
        "exact_top1_task_ids": exact_top1,
        "exact_top2_task_ids": exact_top2,
        "query_top1": query_top1,
        "query_top2": query_top2,
        "query_count": sum(len(solutions[task_id]) for task_id in task_ids),
        "tasks": tasks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-root", type=Path, required=True)
    parser.add_argument("--second-attempt-submission", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--panel-key", default="dev_task_ids")
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    panel = _load(args.panel)
    solutions = _load(args.solutions)
    second = _load(args.second_attempt_submission)
    task_ids = [str(value) for value in panel[args.panel_key]]

    production: dict[str, list[dict[str, Grid]]] = {}
    merged: dict[str, list[dict[str, Grid]]] = {}
    source_sha256: dict[str, str] = {}
    second_nonempty_tasks: list[str] = []
    for task_id in task_ids:
        source_path = args.production_root / task_id / "submission.json"
        source_payload = _load(source_path)
        production_rows = source_payload[task_id]
        second_rows = second[task_id]
        if len(production_rows) != len(second_rows):
            raise ValueError(f"source query count mismatch for {task_id}")
        production[task_id] = production_rows
        merged_rows: list[dict[str, Grid]] = []
        task_has_second = False
        for primary_row, second_row in zip(
            production_rows, second_rows, strict=True
        ):
            candidate = second_row.get("attempt_2")
            if candidate != [[0]]:
                task_has_second = True
            merged_rows.append(
                {
                    "attempt_1": primary_row.get("attempt_1"),
                    "attempt_2": candidate,
                }
            )
        merged[task_id] = merged_rows
        if task_has_second:
            second_nonempty_tasks.append(task_id)
        source_sha256[task_id] = _sha256(source_path)

    primary_score = _score(production, solutions, task_ids)
    union_score = _score(merged, solutions, task_ids)
    gained = sorted(
        set(union_score["exact_top2_task_ids"])
        - set(primary_score["exact_top2_task_ids"])
    )
    changed_points = [
        {
            "task_id": task_id,
            "primary_points": before["top2_points"],
            "union_points": after["top2_points"],
            "delta_points": after["top2_points"] - before["top2_points"],
        }
        for task_id, before, after in zip(
            task_ids,
            primary_score["tasks"],
            union_score["tasks"],
            strict=True,
        )
        if after["top2_points"] != before["top2_points"]
    ]
    result = {
        "status": "audited",
        "interpretation": (
            "Host-side diagnostic only. Solutions were used only after generation "
            "to measure deployable union coverage."
        ),
        "production_root": str(args.production_root),
        "production_submission_sha256_by_task": source_sha256,
        "second_attempt_submission_sha256": _sha256(
            args.second_attempt_submission
        ),
        "panel_sha256": _sha256(args.panel),
        "task_count": len(task_ids),
        "second_attempt_nonempty_task_count": len(second_nonempty_tasks),
        "second_attempt_nonempty_task_ids": second_nonempty_tasks,
        "production_primary": primary_score,
        "production_plus_second_attempt": union_score,
        "delta_official_top2_points": (
            union_score["official_top2_points"]
            - primary_score["official_top2_points"]
        ),
        "gained_fully_solved_task_ids": gained,
        "changed_task_points": changed_points,
        "production_additive": bool(changed_points),
        "label_safe_generation": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
