#!/usr/bin/env python3
"""Verify a sealed NVARC notebook-style prediction without opening labels."""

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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row)
    )


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    challenge_path = args.challenges.resolve()
    summary_path = run_dir / "summary.json"
    submission_path = run_dir / "submission.json"
    require((run_dir / "PREDICTION_COMPLETE").is_file(), "prediction completion marker missing")
    require(summary_path.is_file(), "summary.json missing")
    require(submission_path.is_file(), "submission.json missing")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    challenges = json.loads(challenge_path.read_text(encoding="utf-8"))
    task_ids = summary.get("task_ids")
    require(isinstance(task_ids, list) and task_ids, "task_ids missing")
    require(len(task_ids) == len(set(task_ids)), "duplicate task_ids")
    require(summary.get("run_valid") is True, "run_valid is not true")
    require(summary.get("prediction_only") is True, "run was not prediction-only")
    require(summary.get("solutions_path") is None, "solutions path entered prediction run")
    require(summary.get("score") is None, "prediction run contains a score")
    require(
        summary.get("label_safety")
        == {
            "scored_in_prediction_process": False,
            "solutions_file_opened": False,
            "solutions_opened_after_worker_returned": False,
            "test_outputs_available_to_worker": False,
        },
        "label-safety receipt drift",
    )
    require(set(task_ids) <= set(challenges), "unknown task in summary")
    require(set(submission) == set(task_ids), "submission task coverage mismatch")

    expected_keys = []
    query_count = 0
    for task_id in task_ids:
        tests = challenges[task_id]["test"]
        require(all("output" not in query for query in tests), f"test label in challenge {task_id}")
        require(len(submission[task_id]) == len(tests), f"query coverage mismatch for {task_id}")
        for query_index, attempts in enumerate(submission[task_id]):
            expected_keys.append(f"{task_id}_{query_index}")
            require(set(attempts) == {"attempt_1", "attempt_2"}, f"attempt keys mismatch for {task_id}")
            require(valid_grid(attempts["attempt_1"]), f"invalid attempt_1 for {task_id}")
            require(valid_grid(attempts["attempt_2"]), f"invalid attempt_2 for {task_id}")
            query_count += 1
    expected_set = set(expected_keys)
    decoded = set(summary.get("decoded_result_keys") or [])
    results = set(summary.get("result_keys") or [])
    fallbacks = set(summary.get("fallback_result_keys") or [])
    require(decoded == results, "decoded/result key mismatch")
    require(not (results & fallbacks), "result/fallback key overlap")
    require(results | fallbacks == expected_set, "result-plus-fallback coverage mismatch")
    require(not fallbacks or summary.get("worker_queue_drained") is True, "fallback lacks drained-worker receipt")

    receipt = {
        "schema": "nvarc-notebook-prediction-only-audit-v1",
        "status": "verified_prediction_only",
        "run_dir": str(run_dir),
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": query_count,
        "fallback_result_keys": sorted(fallbacks),
        "fallback_result_count": len(fallbacks),
        "challenge_sha256": sha256(challenge_path),
        "summary_sha256": sha256(summary_path),
        "submission_sha256": sha256(submission_path),
        "elapsed_seconds": summary.get("elapsed_seconds"),
        "score_state": None,
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
