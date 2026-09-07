#!/usr/bin/env python3
"""Score a verified NVARC prediction host-side after prediction finalization."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def candidate_accuracy(candidate: Any, target: list[list[int]]) -> tuple[float, bool]:
    valid_shape = (
        isinstance(candidate, list)
        and len(candidate) == len(target)
        and all(
            isinstance(row, list) and len(row) == len(expected) for row, expected in zip(candidate, target, strict=True)
        )
    )
    if not valid_shape:
        return 0.0, False
    total = sum(len(row) for row in target)
    correct = sum(
        int(cell == expected)
        for row, expected_row in zip(candidate, target, strict=True)
        for cell, expected in zip(row, expected_row, strict=True)
    )
    return correct / total, True


def score_submission(submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
    exact_tasks = []
    query_scores = []
    per_task = {}
    valid_shape_attempts = 0
    for task_id in task_ids:
        task_exact = True
        task_queries = []
        for query_index, target in enumerate(solutions[task_id]):
            attempts = []
            for name in ("attempt_1", "attempt_2"):
                accuracy, shape_ok = candidate_accuracy(submission[task_id][query_index].get(name), target)
                attempts.append(accuracy)
                valid_shape_attempts += int(shape_ok)
            best = max(attempts)
            query_scores.append(best)
            task_queries.append({"attempts": attempts, "best": best})
            task_exact = task_exact and best == 1.0
        if task_exact:
            exact_tasks.append(task_id)
        per_task[task_id] = {"solved": task_exact, "queries": task_queries}
    return {
        "exact_tasks": exact_tasks,
        "exact_task_count": len(exact_tasks),
        "task_count": len(task_ids),
        "macro_best_attempt_cell_accuracy": sum(query_scores) / len(query_scores),
        "valid_shape_attempts": valid_shape_attempts,
        "attempt_count": 2 * len(query_scores),
        "per_task": per_task,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prediction-audit", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    audit_path = args.prediction_audit.resolve()
    submission_path = run_dir / "submission.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "verified_prediction_only":
        raise SystemExit("prediction-only audit is not verified")
    if audit.get("run_dir") != str(run_dir):
        raise SystemExit("prediction audit run directory mismatch")
    if audit.get("submission_sha256") != sha256(submission_path):
        raise SystemExit("submission changed after prediction-only audit")

    # This is intentionally the first solutions read in this process.
    solutions_path = args.solutions.resolve()
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    task_ids = audit["task_ids"]
    if not set(task_ids) <= set(solutions):
        raise SystemExit("solutions do not cover prediction panel")
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    score = score_submission(submission, solutions, task_ids)
    receipt = {
        "schema": "nvarc-notebook-host-score-v1",
        "status": "complete",
        "run_dir": str(run_dir),
        "prediction_audit_sha256": sha256(audit_path),
        "submission_sha256": sha256(submission_path),
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_prediction_audit": True,
        "score": score,
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
