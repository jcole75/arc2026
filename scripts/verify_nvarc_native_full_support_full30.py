#!/usr/bin/env python3
"""Independently verify the sealed native-full-support full-30 comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def close(left: float, right: float) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12)


def verify_manifest(directory: Path) -> dict[str, str]:
    manifest = directory / "SHA256SUMS"
    require(manifest.is_file(), f"missing manifest: {directory}")
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*")
        require(relative not in entries, f"duplicate manifest path: {relative}")
        path = directory / relative
        require(path.is_file(), f"missing manifested file: {path}")
        require(sha256(path) == expected, f"manifest hash mismatch: {path}")
        entries[relative] = expected
    require(entries, f"empty manifest: {directory}")
    return entries


def candidate_accuracy(candidate: Any, target: list[list[int]]) -> tuple[float, bool]:
    valid = (
        isinstance(candidate, list)
        and len(candidate) == len(target)
        and all(
            isinstance(row, list) and len(row) == len(expected) for row, expected in zip(candidate, target, strict=True)
        )
    )
    if not valid:
        return 0.0, False
    total = sum(map(len, target))
    correct = sum(
        cell == expected
        for row, target_row in zip(candidate, target, strict=True)
        for cell, expected in zip(row, target_row, strict=True)
    )
    return correct / total, True


def independent_score(submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
    exact_tasks: list[str] = []
    per_task: dict[str, Any] = {}
    best_scores: list[float] = []
    valid_shapes = 0
    for task_id in task_ids:
        require(len(submission[task_id]) == len(solutions[task_id]), f"query mismatch: {task_id}")
        queries = []
        solved = True
        for prediction, target in zip(submission[task_id], solutions[task_id], strict=True):
            attempts = []
            for key in ("attempt_1", "attempt_2"):
                accuracy, valid = candidate_accuracy(prediction.get(key), target)
                attempts.append(accuracy)
                valid_shapes += int(valid)
            best = max(attempts)
            best_scores.append(best)
            queries.append({"attempts": attempts, "best": best})
            solved = solved and best == 1.0
        if solved:
            exact_tasks.append(task_id)
        per_task[task_id] = {"solved": solved, "queries": queries}
    return {
        "attempt_count": 2 * len(best_scores),
        "exact_task_count": len(exact_tasks),
        "exact_tasks": exact_tasks,
        "macro_best_attempt_cell_accuracy": sum(best_scores) / len(best_scores),
        "per_task": per_task,
        "task_count": len(task_ids),
        "valid_shape_attempts": valid_shapes,
    }


def score_matches(observed: dict[str, Any], expected: dict[str, Any]) -> None:
    for key in ("attempt_count", "exact_task_count", "exact_tasks", "per_task", "task_count", "valid_shape_attempts"):
        require(observed[key] == expected[key], f"score mismatch: {key}")
    require(
        close(observed["macro_best_attempt_cell_accuracy"], expected["macro_best_attempt_cell_accuracy"]),
        "score mismatch: macro accuracy",
    )


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--partition-dir", type=Path, action="append", required=True)
    parser.add_argument("--input-analysis", type=Path, action="append", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-task-count", type=int, default=30)
    args = parser.parse_args()

    full = args.full_dir.resolve()
    comparison_dir = args.comparison_dir.resolve()
    partitions = [path.resolve() for path in args.partition_dir]
    analyses = [path.resolve() for path in args.input_analysis]
    output = args.output_dir.resolve()

    for directory in (*partitions, full, comparison_dir):
        require((directory / "COMPLETE").is_file(), f"completion marker missing: {directory}")
        verify_manifest(directory)

    summary_path = full / "summary.json"
    submission_path = full / "submission.json"
    audit_path = full / "prediction_audit.json"
    score_path = full / "score.json"
    merge_path = full / "merge_receipt.json"
    comparison_path = comparison_dir / "comparison.json"
    summary = load(summary_path)
    submission = load(submission_path)
    audit = load(audit_path)
    score_receipt = load(score_path)
    merge = load(merge_path)
    comparison = load(comparison_path)
    challenges = load(args.challenges.resolve())
    solutions = load(args.solutions.resolve())

    task_ids = summary.get("task_ids")
    require(isinstance(task_ids, list), "summary task IDs missing")
    require(len(task_ids) == args.expected_task_count, "unexpected task count")
    require(len(task_ids) == len(set(task_ids)), "duplicate task ID")
    require(set(submission) == set(task_ids) <= set(challenges) & set(solutions), "task coverage drift")
    require(summary.get("prediction_only") is True, "merged summary is not prediction-only")
    require(summary.get("solutions_path") is None and summary.get("score") is None, "labels entered merged summary")
    require(summary.get("label_safety") == LABEL_SAFETY, "merged label-safety receipt drift")
    require(audit.get("status") == "verified_prediction_only", "prediction audit is not verified")
    require(audit.get("summary_sha256") == sha256(summary_path), "audit summary hash drift")
    require(audit.get("submission_sha256") == sha256(submission_path), "audit submission hash drift")
    require(score_receipt.get("status") == "complete", "host score incomplete")
    require(score_receipt.get("solutions_opened_after_prediction_audit") is True, "score boundary missing")
    require(score_receipt.get("prediction_audit_sha256") == sha256(audit_path), "score audit hash drift")
    require(score_receipt.get("submission_sha256") == sha256(submission_path), "score submission hash drift")
    require(score_receipt.get("solutions_sha256") == sha256(args.solutions.resolve()), "solutions hash drift")

    independently_scored = independent_score(submission, solutions, task_ids)
    score_matches(score_receipt["score"], independently_scored)

    require(merge.get("status") == "merged_prediction_only", "merge receipt incomplete")
    require(merge.get("summary_sha256") == sha256(summary_path), "merge summary hash drift")
    require(merge.get("submission_sha256") == sha256(submission_path), "merge submission hash drift")
    require(merge.get("challenge_sha256") == sha256(args.challenges.resolve()), "challenge hash drift")
    require(merge.get("task_ids") == task_ids, "merge task order drift")
    partition_map = {str(path): path for path in partitions}
    merged_tasks: list[str] = []
    for receipt in merge.get("partitions", []):
        source = partition_map.pop(receipt["run_dir"], None)
        require(source is not None, "unexpected merge partition")
        for name, key in (
            ("summary.json", "summary_sha256"),
            ("submission.json", "submission_sha256"),
            ("prediction_audit.json", "prediction_audit_sha256"),
        ):
            require(receipt[key] == sha256(source / name), f"partition receipt drift: {source}")
        merged_tasks.extend(receipt["task_ids"])
    require(not partition_map, "merge omitted a partition")
    require(
        len(merged_tasks) == len(set(merged_tasks)) and set(merged_tasks) == set(task_ids), "partition task overlap/gap"
    )

    require(comparison.get("status") == "complete", "comparison incomplete")
    native = comparison["native"]
    for key in ("exact_tasks", "exact_task_count", "task_count"):
        require(native["score"][key] == independently_scored[key], f"comparison native score drift: {key}")
    require(
        close(
            native["score"]["macro_best_attempt_cell_accuracy"],
            independently_scored["macro_best_attempt_cell_accuracy"],
        ),
        "comparison native macro drift",
    )
    require(close(native["elapsed_seconds"], summary["elapsed_seconds"]), "comparison native elapsed drift")
    require(close(native["seconds_per_task"], summary["elapsed_seconds"] / len(task_ids)), "native seconds/task drift")

    source_records: dict[str, dict[str, Any]] = {}
    for path in analyses:
        analysis = load(path)
        require(analysis.get("status") == "complete", f"input analysis incomplete: {path}")
        require(
            comparison["hashes"]["input_analysis_sha256"][str(path)] == sha256(path), f"analysis hash drift: {path}"
        )
        for record in analysis["records"]:
            require(record["arm"] not in source_records, f"duplicate input arm: {record['arm']}")
            source_records[record["arm"]] = record
    native_exact = set(independently_scored["exact_tasks"])
    seen_arms = set()
    for record in comparison["records"]:
        arm = record["arm"]
        source = source_records[arm]
        seen_arms.add(arm)
        source_score = source["score"]
        input_exact = set(source_score["exact_tasks"])
        reported_score = record["pilot_score"]
        require(
            set(reported_score["exact_tasks"]) == set(source_score["exact_tasks"]),
            f"input exact drift: {arm}",
        )
        require(reported_score["exact_task_count"] == source_score["exact_task_count"], f"input count drift: {arm}")
        require(
            close(reported_score["macro_best_attempt_cell_accuracy"], source_score["macro_best_attempt_cell_accuracy"]),
            f"input macro drift: {arm}",
        )
        require(record["input_unique_exact_tasks"] == sorted(input_exact - native_exact), f"input unique drift: {arm}")
        require(
            record["native_unique_exact_tasks"] == sorted(native_exact - input_exact), f"native unique drift: {arm}"
        )
        require(record["union_exact_tasks"] == sorted(native_exact | input_exact), f"union drift: {arm}")
        require(record["union_exact_task_count"] == len(native_exact | input_exact), f"union count drift: {arm}")
        input_seconds = (float(source["ttt_seconds"]) + float(source["decode_seconds"])) / int(
            source_score["task_count"]
        )
        require(close(record["input_seconds_per_task"], input_seconds), f"input timing drift: {arm}")
        require(
            close(record["input_throughput_speedup_vs_native"], native["seconds_per_task"] / input_seconds),
            f"speedup drift: {arm}",
        )
    require(seen_arms == source_records.keys(), "comparison omitted or added an input arm")

    receipt = {
        "schema": "nvarc-native-full-support-full30-independent-verification-v1",
        "status": "verified",
        "task_ids": task_ids,
        "independent_score": independently_scored,
        "native_seconds_per_task": native["seconds_per_task"],
        "comparison_records_verified": len(seen_arms),
        "hashes": {
            "full_manifest_sha256": sha256(full / "SHA256SUMS"),
            "comparison_manifest_sha256": sha256(comparison_dir / "SHA256SUMS"),
            "score_sha256": sha256(score_path),
            "comparison_sha256": sha256(comparison_path),
            "solutions_sha256": sha256(args.solutions.resolve()),
        },
    }
    atomic_json(output / "verification.json", receipt)
    (output / "VERIFY_COMPLETE").write_text("verified\n", encoding="utf-8")
    manifest_lines = [f"{sha256(output / name)}  {name}" for name in ("VERIFY_COMPLETE", "verification.json")]
    (output / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
