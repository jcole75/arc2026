#!/usr/bin/env python3
"""Audit CodeT5 groupwise output without accepting ARC solution labels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from model_artifact_manifest import verify_manifest
from run_codet5_large_holdout_ttt import atomic_json, sha256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(
            isinstance(cell, int) and not isinstance(cell, bool) and 0 <= cell <= 9
            for row in value
            for cell in row
        )
    )


def audit(run_dir: Path, challenge_path: Path) -> dict[str, Any]:  # noqa: PLR0915
    run_dir = run_dir.resolve()
    challenge_path = challenge_path.resolve()
    require((run_dir / "COMPLETE").is_file(), "completion marker is missing")
    require(not (run_dir / "FAILED").exists(), "failure marker exists")
    paths = {name: run_dir / name for name in ("config.json", "result.json", "submission.json")}
    for name, path in paths.items():
        require(path.is_file(), f"missing {name}")
    config = json.loads(paths["config.json"].read_text())
    result = json.loads(paths["result.json"].read_text())
    submission = json.loads(paths["submission.json"].read_text())
    challenges = json.loads(challenge_path.read_text())
    require(config.get("schema") == "arc2026.codet5-groupwise-input-only-task-id.v1", "config schema mismatch")
    require(result.get("schema") == config["schema"], "result schema mismatch")
    require(result.get("status") == "complete", "result status is not complete")
    require(result.get("score") is None and result.get("score_receipt") is None, "run was scored")
    require(result.get("config_sha256") == sha256(paths["config.json"]), "config hash mismatch")
    require(result.get("submission_sha256") == sha256(paths["submission.json"]), "submission hash mismatch")
    require(result.get("challenge_sha256") == sha256(challenge_path), "challenge hash mismatch")
    require(config.get("challenge_sha256") == result["challenge_sha256"], "challenge receipt drift")
    task_ids = result.get("task_ids")
    require(isinstance(task_ids, list) and task_ids, "task IDs missing")
    require(len(task_ids) == len(set(task_ids)), "duplicate task IDs")
    require(config.get("task_ids") == task_ids, "task order mismatch")
    require(set(submission) == set(task_ids), "submission task coverage mismatch")
    source_receipt = config.get("source_receipt")
    require(isinstance(source_receipt, dict) and source_receipt, "source receipt missing")
    snapshot_files = {
        path.relative_to(run_dir / "source_snapshot").as_posix()
        for path in (run_dir / "source_snapshot").rglob("*")
        if path.is_file()
    }
    require(snapshot_files == set(source_receipt), "source snapshot file set mismatch")
    for relative, entry in source_receipt.items():
        snapshot = run_dir / entry["snapshot"]
        require(snapshot.is_file(), f"source snapshot missing: {relative}")
        require(snapshot.stat().st_size == entry["bytes"], f"source snapshot size mismatch: {relative}")
        require(sha256(snapshot) == entry["sha256"], f"source snapshot hash mismatch: {relative}")
    safety = result.get("label_safety", {})
    require(safety == config.get("label_safety"), "label-safety receipt drift")
    require(safety.get("solutions_argument_supported") is False, "solutions argument safety drift")
    require(safety.get("test_outputs_rejected") is True, "test-output safety drift")
    manifest_path = Path(config["model_manifest"])
    require(manifest_path.is_file(), "model manifest is unavailable")
    require(config.get("model_manifest_sha256") == sha256(manifest_path), "config model-manifest hash mismatch")
    require(result.get("model_manifest_sha256") == sha256(manifest_path), "result model-manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    verified = verify_manifest(
        manifest,
        Path(config["model"]),
        required_files=("config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json"),
    )
    require(config.get("verified_model_files") == verified["files"], "verified model-file receipt drift")
    query_count = 0
    for task_id in task_ids:
        require(task_id in challenges, f"unknown task: {task_id}")
        queries = challenges[task_id].get("test") or []
        require(
            queries and all(set(query) == {"input"} for query in queries),
            f"test label or malformed query: {task_id}",
        )
        outputs = submission[task_id]
        require(len(outputs) == len(queries), f"query coverage mismatch: {task_id}")
        for output in outputs:
            require(set(output) == {"attempt_1", "attempt_2"}, f"attempt keys mismatch: {task_id}")
            require(valid_grid(output["attempt_1"]) and valid_grid(output["attempt_2"]), f"invalid grid: {task_id}")
        query_count += len(queries)
    require(result.get("query_count") == query_count, "query count mismatch")
    groups = result.get("group_reports")
    require(isinstance(groups, list) and groups, "group reports missing")
    require([task for group in groups for task in group["task_ids"]] == task_ids, "group task order mismatch")
    total_examples = 0
    total_requested = 0
    total_valid = 0
    for group in groups:
        group_tasks = group["task_ids"]
        steps = int(group["optimizer_steps"])
        support_counts = [int(config["support_counts"][task]) for task in group_tasks]
        expected_batch = sum(support_counts)
        expected_examples = steps * expected_batch
        require(group["physical_batch_size"] == expected_batch, "physical batch mismatch")
        require(group["training_examples"] == expected_examples, "training example mismatch")
        require(group["training_examples_per_task"] == steps * support_counts[0], "per-task example mismatch")
        require(group["ttt_seconds"] > 0 and group["decode_seconds"] > 0, "invalid timing")
        require(
            group["ttt_peak_allocated_bytes"] > 0
            and group["decode_peak_allocated_bytes"] > 0,
            "missing GPU memory peak",
        )
        usage = group["task_view_pair_example_counts"]
        require(set(usage) == set(group_tasks), "training stream task mismatch")
        for task_id in group_tasks:
            pair_counts: dict[str, int] = {}
            for by_pair in usage[task_id].values():
                for pair, count in by_pair.items():
                    pair_counts[pair] = pair_counts.get(pair, 0) + int(count)
            require(len(pair_counts) == int(config["support_counts"][task_id]), "support-pair coverage mismatch")
            require(all(count == steps for count in pair_counts.values()), "support-pair stream count mismatch")
        task_receipts = group["tasks"]
        require([entry["task_id"] for entry in task_receipts] == group_tasks, "decode task order mismatch")
        requested = 0
        valid = 0
        for entry in task_receipts:
            expected = entry["query_count"] * int(result["decode_view_count"])
            require(entry["requested_views"] == expected, "requested AIRV count mismatch")
            require(0 <= entry["valid_views"] <= expected, "valid AIRV count mismatch")
            require(len(entry["decode_tokens_sha256"]) == 64, "decode token hash missing")
            requested += expected
            valid += entry["valid_views"]
        require(group["requested_decode_attempts"] == requested, "group requested AIRV mismatch")
        require(group["valid_decode_attempts"] == valid, "group valid AIRV mismatch")
        total_examples += expected_examples
        total_requested += requested
        total_valid += valid
    return {
        "schema": "arc2026.codet5-groupwise-prediction-only-audit.v1",
        "status": "verified_prediction_only",
        "run_dir": str(run_dir),
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "query_count": query_count,
        "group_count": len(groups),
        "total_training_examples": total_examples,
        "requested_decode_attempts": total_requested,
        "valid_decode_attempts": total_valid,
        "config_sha256": sha256(paths["config.json"]),
        "result_sha256": sha256(paths["result.json"]),
        "submission_sha256": sha256(paths["submission.json"]),
        "challenge_sha256": sha256(challenge_path),
        "model_manifest_sha256": sha256(manifest_path),
        "score_state": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in ("SOLUTIONS", "ARC_SOLUTIONS", "ARC_SOLUTION_PATH"):
        os.environ.pop(name, None)
    receipt = audit(args.run_dir, args.challenges)
    if args.output:
        atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
