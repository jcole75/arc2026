#!/usr/bin/env python3
"""Merge sealed label-free NVARC prediction partitions for later host scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


LABEL_SAFETY = {
    "scored_in_prediction_process": False,
    "solutions_file_opened": False,
    "solutions_opened_after_worker_returned": False,
    "test_outputs_available_to_worker": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--expected-task-ids", required=True)
    args = parser.parse_args()

    challenge_path = args.challenges.resolve()
    challenges = load(challenge_path)
    expected = args.expected_task_ids.split(",")
    require(len(expected) == len(set(expected)), "duplicate expected task ID")
    require(set(expected) <= set(challenges), "expected tasks missing from challenges")

    submissions: dict[str, Any] = {}
    result_keys: list[str] = []
    elapsed_seconds = 0.0
    partition_receipts = []
    common_model = None
    common_settings = None
    for source_arg in args.run_dir:
        source = source_arg.resolve()
        require((source / "COMPLETE").is_file(), f"partition incomplete: {source}")
        require((source / "PREDICTION_VERIFIED").is_file(), f"partition unaudited: {source}")
        summary_path = source / "summary.json"
        submission_path = source / "submission.json"
        audit_path = source / "prediction_audit.json"
        summary, submission, audit = load(summary_path), load(submission_path), load(audit_path)
        require(audit.get("status") == "verified_prediction_only", f"bad audit: {source}")
        require(audit.get("run_dir") == str(source), f"audit path drift: {source}")
        require(audit.get("summary_sha256") == sha256(summary_path), f"summary hash drift: {source}")
        require(audit.get("submission_sha256") == sha256(submission_path), f"submission hash drift: {source}")
        require(summary.get("prediction_only") is True, f"partition not prediction-only: {source}")
        require(summary.get("solutions_path") is None, f"solutions path in partition: {source}")
        require(summary.get("score") is None, f"score in prediction summary: {source}")
        require(summary.get("label_safety") == LABEL_SAFETY, f"label-safety drift: {source}")
        task_ids = summary.get("task_ids")
        require(isinstance(task_ids, list) and set(task_ids) == set(submission), f"task drift: {source}")
        require(not (set(task_ids) & set(submissions)), f"overlapping prediction partition: {source}")
        for task_id in task_ids:
            submissions[task_id] = submission[task_id]
        keys = summary.get("result_keys") or []
        decoded = summary.get("decoded_result_keys") or []
        fallbacks = summary.get("fallback_result_keys") or []
        expected_keys = summary.get("expected_result_keys") or []
        require(sorted(keys) == sorted(decoded), f"decode key drift: {source}")
        require(not (set(keys) & set(fallbacks)), f"result/fallback overlap: {source}")
        require(sorted(set(keys) | set(fallbacks)) == sorted(expected_keys), f"result key drift: {source}")
        require(not fallbacks or summary.get("worker_queue_drained") is True, f"fallback receipt missing: {source}")
        result_keys.extend(keys)
        result_keys.extend(fallbacks)
        elapsed_seconds += float(summary["elapsed_seconds"])
        model = summary.get("model_path")
        settings = summary.get("executed_settings")
        common_model = model if common_model is None else common_model
        common_settings = settings if common_settings is None else common_settings
        require(model == common_model and settings == common_settings, f"recipe drift: {source}")
        partition_receipts.append(
            {
                "run_dir": str(source),
                "task_ids": task_ids,
                "summary_sha256": sha256(summary_path),
                "submission_sha256": sha256(submission_path),
                "prediction_audit_sha256": sha256(audit_path),
                "fallback_result_keys": fallbacks,
            }
        )

    require(set(submissions) == set(expected), "prediction partitions do not exactly cover expected tasks")
    ordered_submission = {task_id: submissions[task_id] for task_id in expected}
    output = args.output_dir.resolve()
    summary = {
        "schema": "nvarc-notebook-merged-prediction-only-v1",
        "task_ids": expected,
        "data_path": str(challenge_path),
        "solutions_path": None,
        "prediction_only": True,
        "label_safety": LABEL_SAFETY,
        "model_path": common_model,
        "executed_settings": common_settings,
        "elapsed_seconds": elapsed_seconds,
        "decoded_result_keys": result_keys,
        "result_keys": result_keys,
        "expected_result_keys": result_keys,
        "run_valid": True,
        "score": None,
        "partition_merge_only": True,
        "partitions": partition_receipts,
    }
    atomic_json(output / "submission.json", ordered_submission)
    atomic_json(output / "summary.json", summary)
    receipt = {
        "schema": "nvarc-prediction-partition-merge-v1",
        "status": "merged_prediction_only",
        "challenge_sha256": sha256(challenge_path),
        "task_ids": expected,
        "partitions": partition_receipts,
        "summary_sha256": sha256(output / "summary.json"),
        "submission_sha256": sha256(output / "submission.json"),
    }
    atomic_json(output / "merge_receipt.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
