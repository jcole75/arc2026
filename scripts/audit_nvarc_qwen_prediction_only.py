#!/usr/bin/env python3
"""Audit a completed groupwise Qwen TTT run without accepting ARC labels."""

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
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    challenge_path = args.challenges.resolve()
    require((run_dir / "COMPLETE").is_file(), "completion marker is missing")
    require(not (run_dir / "FAILED").exists(), "failure marker exists")
    paths = {name: run_dir / name for name in ("config.json", "result.json", "submission.json")}
    for name, path in paths.items():
        require(path.is_file(), f"missing {name}")

    config = json.loads(paths["config.json"].read_text(encoding="utf-8"))
    result = json.loads(paths["result.json"].read_text(encoding="utf-8"))
    submission = json.loads(paths["submission.json"].read_text(encoding="utf-8"))
    challenges = json.loads(challenge_path.read_text(encoding="utf-8"))
    task_ids = result.get("task_ids")
    require(isinstance(task_ids, list) and task_ids, "result task_ids must be nonempty")
    require(len(task_ids) == len(set(task_ids)), "result task_ids contain duplicates")
    require(result.get("status") == "complete", "result status is not complete")
    require(result.get("score") is None and result.get("score_receipt") is None, "run was scored")
    require(result.get("challenge_sha256") == sha256(challenge_path), "challenge hash mismatch")
    require(config.get("challenge_sha256") == result.get("challenge_sha256"), "config/result challenge mismatch")
    require(config.get("task_ids") == task_ids, "config/result task ordering mismatch")
    require(set(submission) == set(task_ids), "submission task coverage mismatch")
    require(result.get("submission_sha256") == sha256(paths["submission.json"]), "submission hash mismatch")
    require(result.get("label_safety", {}).get("solutions_argument_supported") is False, "label-safety receipt drift")
    require(result.get("label_safety", {}).get("test_outputs_read") is False, "test-output receipt drift")

    for task_id in task_ids:
        require(task_id in challenges, f"unknown challenge task {task_id}")
        require(all("output" not in query for query in challenges[task_id]["test"]), f"test label in challenge {task_id}")
        outputs = submission[task_id]
        require(len(outputs) == len(challenges[task_id]["test"]), f"query coverage mismatch for {task_id}")
        for output in outputs:
            require(set(output) == {"attempt_1", "attempt_2"}, f"attempt keys mismatch for {task_id}")
            require(valid_grid(output["attempt_1"]) and valid_grid(output["attempt_2"]), f"invalid grid for {task_id}")

    groups = result.get("group_reports")
    require(isinstance(groups, list) and groups, "group reports missing")
    require([task for group in groups for task in group["task_ids"]] == task_ids, "group task ordering mismatch")
    total_training_examples = 0
    valid_views = 0
    requested_views = 0
    for group in groups:
        steps = int(group["optimizer_steps"])
        require(group["physical_batch_size"] == len(group["task_ids"]), "physical batch/group mismatch")
        require(group["training_examples"] == steps * len(group["task_ids"]), "training example mismatch")
        require(group["training_examples_per_task"] == steps, "per-task example mismatch")
        require(group["ttt_seconds"] > 0 and group["decode_seconds"] > 0, "nonpositive timing")
        require(group["ttt_peak_allocated_bytes"] > 0 and group["decode_peak_allocated_bytes"] > 0, "missing memory peak")
        usage = group["task_view_pair_example_counts"]
        require(set(usage) == set(group["task_ids"]), "stream task coverage mismatch")
        for task_id, by_view in usage.items():
            count = sum(int(n) for by_pair in by_view.values() for n in by_pair.values())
            require(count == steps, f"stream count mismatch for {task_id}")
        task_receipts = group["tasks"]
        require([entry["task_id"] for entry in task_receipts] == group["task_ids"], "decode task ordering mismatch")
        for entry in task_receipts:
            task_id = entry["task_id"]
            expected_views = result["decode_view_count"] * len(challenges[task_id]["test"])
            require(entry["requested_views"] == expected_views, f"requested AIRV count mismatch for {task_id}")
            require(0 <= entry["valid_views"] <= entry["requested_views"], "invalid parsed-view count")
            require(len(entry["decode_tokens_sha256"]) == 64, "decode token hash missing")
            valid_views += entry["valid_views"]
            requested_views += entry["requested_views"]
        total_training_examples += group["training_examples"]

    receipt = {
        "schema": "nvarc-qwen-prediction-only-audit-v1",
        "status": "verified_prediction_only",
        "run_dir": str(run_dir),
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "group_count": len(groups),
        "optimizer_steps_per_group": [group["optimizer_steps"] for group in groups],
        "total_training_examples": total_training_examples,
        "requested_decode_views": requested_views,
        "valid_decode_views": valid_views,
        "ttt_seconds": sum(group["ttt_seconds"] for group in groups),
        "decode_seconds": sum(group["decode_seconds"] for group in groups),
        "ttt_peak_allocated_bytes": max(group["ttt_peak_allocated_bytes"] for group in groups),
        "decode_peak_allocated_bytes": max(group["decode_peak_allocated_bytes"] for group in groups),
        "challenge_sha256": sha256(challenge_path),
        "config_sha256": sha256(paths["config.json"]),
        "result_sha256": sha256(paths["result.json"]),
        "submission_sha256": sha256(paths["submission.json"]),
        "score_state": None,
    }
    if args.output:
        atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
