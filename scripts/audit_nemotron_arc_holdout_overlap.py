#!/usr/bin/env python3
"""Audit ARC task overlap between a fixed holdout and Nemotron RL JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _canonical_problem(problem: dict[str, Any]) -> dict[str, Any]:
    return {
        "train": problem.get("train"),
        "test_input": problem.get("test_input"),
        "expected_output": problem.get("expected_output"),
    }


def _matching_query_indices(
    row_problem: dict[str, Any],
    task: dict[str, Any],
    outputs: list[Any],
) -> list[int]:
    if row_problem.get("train") != task.get("train"):
        return []
    return [
        index
        for index, test_case in enumerate(task.get("test", []))
        if row_problem.get("test_input") == test_case.get("input")
        and index < len(outputs)
        and row_problem.get("expected_output") == outputs[index]
    ]


def _audit_file(
    path: Path,
    holdout_ids: set[str],
    tasks: dict[str, Any],
    solutions: dict[str, list[Any]],
) -> dict[str, Any]:
    row_count = 0
    task_counts: Counter[str] = Counter()
    matched_rows: list[dict[str, Any]] = []
    for line in path.open():
        row_count += 1
        row = json.loads(line)
        task_id = str(row.get("task_id") or row.get("problem_id") or "")
        task_counts[task_id] += 1
        if task_id not in holdout_ids:
            continue

        direct_problem = _canonical_problem(row)
        original = row.get("original_problem")
        original_problem = _canonical_problem(original) if isinstance(original, dict) else {}
        metadata = row.get("metadata") or {}
        matched_rows.append(
            {
                "task_id": task_id,
                "problem_id": row.get("problem_id"),
                "direct_exact_query_indices": _matching_query_indices(
                    direct_problem, tasks[task_id], solutions[task_id]
                ),
                "original_exact_query_indices": _matching_query_indices(
                    original_problem, tasks[task_id], solutions[task_id]
                ),
                "augmentation": row.get("augmentation"),
                "metadata_applied_augmentations": metadata.get("applied_augmentations", []),
                "generator": metadata.get("llm_uri"),
                "used_in": row.get("used_in", []),
            }
        )

    overlap_ids = sorted(holdout_ids.intersection(task_counts))
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "row_count": row_count,
        "holdout_overlap_task_count": len(overlap_ids),
        "holdout_overlap_task_ids": overlap_ids,
        "holdout_overlap_row_count": len(matched_rows),
        "direct_exact_row_count": sum(bool(row["direct_exact_query_indices"]) for row in matched_rows),
        "original_exact_row_count": sum(bool(row["original_exact_query_indices"]) for row in matched_rows),
        "matched_rows": matched_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tasks = _load_json(args.challenges)
    solutions = _load_json(args.solutions)
    holdout_ids = set(tasks).intersection(solutions)
    files = []
    for variant in ("python_inductive", "transductive"):
        for split in ("train", "validation"):
            path = args.dataset_root / "data" / variant / f"{split}.jsonl"
            files.append(
                {
                    "variant": variant,
                    "split": split,
                    **_audit_file(path, holdout_ids, tasks, solutions),
                }
            )

    report = {
        "scope": {
            "holdout_task_count": len(holdout_ids),
            "holdout_task_ids": sorted(holdout_ids),
            "challenge_path": str(args.challenges),
            "challenge_sha256": _sha256(args.challenges),
            "solutions_path": str(args.solutions),
            "solutions_sha256": _sha256(args.solutions),
            "dataset_root": str(args.dataset_root),
            "dataset_readme_sha256": _sha256(args.dataset_root / "README.md"),
        },
        "files": files,
        "interpretation_boundary": (
            "Task-ID presence in validation is expected evaluation overlap, not evidence of training "
            "leakage. Training overlap is reported separately. Exact signatures check the published "
            "row and original_problem fields against each holdout query; transformed validation rows "
            "can share a task ID without byte-identical grids."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "files": [
            {
                "variant": item["variant"],
                "split": item["split"],
                "rows": item["row_count"],
                "overlap_tasks": item["holdout_overlap_task_count"],
                "overlap_rows": item["holdout_overlap_row_count"],
                "direct_exact_rows": item["direct_exact_row_count"],
                "original_exact_rows": item["original_exact_row_count"],
            }
            for item in files
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
