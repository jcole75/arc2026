#!/usr/bin/env python3
"""Independently verify the input-only, zero-support NVARC Qwen baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def cell_accuracy(candidate: list[list[int]], target: list[list[int]]) -> float:
    if not candidate or len(candidate) != len(target):
        return 0.0
    if any(len(row) != len(gold) for row, gold in zip(candidate, target, strict=True)):
        return 0.0
    total = sum(len(row) for row in target)
    correct = sum(
        int(value == gold)
        for row, gold_row in zip(candidate, target, strict=True)
        for value, gold in zip(row, gold_row, strict=True)
    )
    return correct / total if total else 0.0


def independent_score(
    submission: dict[str, list[dict[str, list[list[int]]]]],
    solutions: dict[str, list[list[list[int]]]],
    task_ids: list[str],
) -> dict[str, Any]:
    task_hits = 0
    query_hits = 0
    cell_scores: list[float] = []
    for task_id in task_ids:
        predictions = submission[task_id]
        targets = solutions[task_id]
        if len(predictions) != len(targets):
            raise ValueError(f"query-count mismatch: {task_id}")
        solved = True
        for prediction, target in zip(predictions, targets, strict=True):
            candidates = [prediction["attempt_1"], prediction["attempt_2"]]
            exact = any(candidate == target for candidate in candidates)
            query_hits += int(exact)
            solved = solved and exact
            cell_scores.append(max(cell_accuracy(candidate, target) for candidate in candidates))
        task_hits += int(solved)
    return {
        "task_hits": task_hits,
        "total_tasks": len(task_ids),
        "query_hits": query_hits,
        "total_queries": sum(len(solutions[task_id]) for task_id in task_ids),
        "query_weighted_best_attempt_cell_accuracy": sum(cell_scores) / len(cell_scores),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    challenges_path = args.challenges.resolve()
    solutions_path = args.solutions.resolve()
    challenges = load(challenges_path)
    solutions = load(solutions_path)
    task_ids = ["task_5", "task_7", "task_20", "task_24", "task_30"]
    expected = {"zero_support_airv4", "zero_support_airv128"}
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != expected:
        raise ValueError(f"zero-support arm mismatch: {actual ^ expected}")

    copy_submission = {
        task_id: [
            {"attempt_1": query["input"], "attempt_2": query["input"]}
            for query in challenges[task_id]["test"]
        ]
        for task_id in task_ids
    }
    copy_score = independent_score(copy_submission, solutions, task_ids)
    records = []
    for arm in sorted(expected):
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission_path = arm_root / "submission.json"
        submission = load(submission_path)
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered pre-prediction config: {arm}")
        if result["status"] != "complete" or result["task_ids"] != task_ids:
            raise ValueError(f"incomplete result or panel drift: {arm}")
        if result["steps"] != 0 or result["prompt_enabled"]:
            raise ValueError(f"zero-support/no-ID recipe drift: {arm}")
        if result["ttt_contract"] != "no support examples consumed; decode the visible input board only":
            raise ValueError(f"support-usage contract drift: {arm}")
        if result["submission_sha256"] != digest(submission_path):
            raise ValueError(f"submission hash mismatch: {arm}")
        for task in result["task_reports"]:
            if (
                task["optimizer_steps"] != 0
                or task["prompt_optimizer_steps"] != 0
                or task["training_examples"] != 0
                or task["support_examples_consumed"] != 0
                or task["initial_loss"] is not None
                or task["final_loss"] is not None
            ):
                raise ValueError(f"support or optimizer activity detected: {arm}:{task['task_id']}")
        receipt = result["score_receipt"]
        if (
            not receipt["scored_after_submission_was_finalized"]
            or receipt["submission_sha256"] != result["submission_sha256"]
            or receipt["solutions_sha256"] != digest(solutions_path)
        ):
            raise ValueError(f"post-submission score receipt drift: {arm}")
        score = independent_score(submission, solutions, task_ids)
        for key in ("task_hits", "total_tasks", "query_hits", "total_queries"):
            if int(score[key]) != int(result["score"][key]):
                raise ValueError(f"independent exact-score mismatch: {arm}:{key}")
        records.append(
            {
                "arm": arm,
                "views": result["views"] if isinstance(result["views"], int) else len(result["views"]),
                "decode_batch_size": result["decode_batch_size"],
                "score": score,
                "score_identical_to_copy": score == copy_score,
                "submission_sha256": result["submission_sha256"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )

    report = {
        "status": "verified_complete",
        "root": str(root),
        "task_ids": task_ids,
        "solutions_sha256": digest(solutions_path),
        "challenges_sha256": digest(challenges_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "support_safety": "zero support examples consumed and zero optimizer updates for every task",
        "label_safety": "labels absent from pre-prediction configs and opened only after each submission was finalized",
        "copy_input_score": copy_score,
        "records": records,
    }
    verification = root / "verification"
    verification.mkdir(parents=True, exist_ok=True)
    atomic_json(verification / "final_verification.json", report)
    (verification / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
