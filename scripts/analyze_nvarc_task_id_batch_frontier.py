#!/usr/bin/env python3
"""Consolidate exact, partial, time, and memory metrics for a TTT batch frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument(
        "--require-prediction-only",
        action="store_true",
        help=(
            "Require every evaluator result to contain no score or solution receipt; "
            "solutions are opened only after the frontier marker and all submissions exist."
        ),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_accuracy(candidate: Any, target: list[list[int]]) -> tuple[float, bool]:
    valid_shape = (
        isinstance(candidate, list)
        and len(candidate) == len(target)
        and all(
            isinstance(row, list) and len(row) == len(expected)
            for row, expected in zip(candidate, target, strict=True)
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


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def optional_mean(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if present and len(present) != len(values):
        raise ValueError("mixed present/missing TTT loss endpoints")
    return sum(present) / len(present) if present else None


def metric_text(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    frontier_marker = root / "FRONTIER_COMPLETE"
    if not frontier_marker.is_file():
        raise FileNotFoundError("refusing to open solutions before FRONTIER_COMPLETE")
    frozen = []
    prediction_receipts = []
    for result_path in sorted(root.glob("*/result.json")):
        arm_root = result_path.parent
        arm = arm_root.name
        submission_path = arm_root / "submission.json"
        config_path = arm_root / "config.json"
        if not (arm_root / "COMPLETE").is_file() or not submission_path.is_file():
            raise FileNotFoundError(f"frontier marked complete with incomplete arm: {arm}")
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered pre-prediction config: {arm}")
        if args.require_prediction_only and (
            result.get("score") is not None
            or result.get("score_receipt") is not None
            or (arm_root / "score_receipt.json").exists()
        ):
            raise ValueError(f"prediction-only arm contains inline scoring state: {arm}")
        submission_sha256 = sha256(submission_path)
        if submission_sha256 != result["submission_sha256"]:
            raise ValueError(f"submission hash mismatch in {arm}")
        submission = json.loads(submission_path.read_text(encoding="utf-8"))
        frozen.append((arm, result, submission, submission_path))
        prediction_receipts.append(
            {
                "arm": arm,
                "config_sha256": sha256(config_path),
                "result_sha256": sha256(result_path),
                "submission_sha256": submission_sha256,
            }
        )
    if not frozen:
        raise ValueError("frontier contains no finalized prediction arms")

    # This is intentionally the first solutions-file read in this process.
    solutions_path = args.solutions.resolve()
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    solutions_sha256 = sha256(solutions_path)
    arms = []
    for arm, result, submission, submission_path in frozen:
        per_task = {}
        query_scores = []
        valid_shapes = 0
        exact_tasks = []
        for task_id in result["task_ids"]:
            task_scores = []
            task_exact = True
            for query_index, target in enumerate(solutions[task_id]):
                output = submission[task_id][query_index]
                attempts = []
                for name in ("attempt_1", "attempt_2"):
                    accuracy, shape_ok = candidate_accuracy(output.get(name), target)
                    attempts.append(accuracy)
                    valid_shapes += int(shape_ok)
                best = max(attempts)
                query_scores.append(best)
                task_scores.append({"attempts": attempts, "best": best})
                task_exact = task_exact and best == 1.0
            if task_exact:
                exact_tasks.append(task_id)
            per_task[task_id] = {"queries": task_scores, "solved": task_exact}
        reports = result["task_reports"]
        ttt_seconds = sum(float(report["ttt_seconds"]) for report in reports)
        decode_seconds = sum(float(report["decode_seconds"]) for report in reports)
        examples = sum(int(report["training_examples"]) for report in reports)
        updates = sum(int(report["optimizer_steps"]) for report in reports)
        prompt_updates = sum(int(report.get("prompt_optimizer_steps", 0)) for report in reports)
        arms.append(
            {
                "arm": arm,
                "mode": result["mode"],
                "prompt_enabled": result["prompt_enabled"],
                "model": result["model"],
                "train_batch_size": result["train_batch_size"],
                "decode_batch_size": result["decode_batch_size"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "prompt_steps": result.get("prompt_steps"),
                "lora_learning_rate": result["lora_learning_rate"],
                "conditioning_checkpoint": result.get("conditioning_checkpoint"),
                "conditioning_checkpoint_sha256": result.get("conditioning_checkpoint_sha256"),
                "exact_tasks": exact_tasks,
                "exact_task_count": len(exact_tasks),
                "task_count": len(result["task_ids"]),
                "macro_best_attempt_cell_accuracy": sum(query_scores) / len(query_scores),
                "valid_shape_attempts": valid_shapes,
                "attempt_count": 2 * len(query_scores),
                "training_examples": examples,
                "optimizer_updates": updates,
                "prompt_optimizer_updates": prompt_updates,
                "ttt_seconds": ttt_seconds,
                "ttt_examples_per_second": examples / ttt_seconds if ttt_seconds else None,
                "ttt_updates_per_second": updates / ttt_seconds if ttt_seconds else None,
                "mean_initial_loss": optional_mean(
                    [report.get("initial_loss") for report in reports]
                ),
                "mean_final_loss": optional_mean(
                    [report.get("final_loss") for report in reports]
                ),
                "decode_seconds": decode_seconds,
                "max_ttt_peak_allocated_bytes": max(
                    int(report["ttt_peak_allocated_bytes"]) for report in reports
                ),
                "max_decode_peak_allocated_bytes": max(
                    int(report["decode_peak_allocated_bytes"]) for report in reports
                ),
                "submission_sha256": result["submission_sha256"],
                "per_task": per_task,
            }
        )
    summary = {
        "run_root": str(root),
        "solutions": str(solutions_path),
        "solutions_sha256": solutions_sha256,
        "frontier_complete": True,
        "prediction_only_required": bool(args.require_prediction_only),
        "solutions_opened_after_frontier_complete": True,
        "prediction_receipts": prediction_receipts,
        "arm_count": len(arms),
        "arms": arms,
    }
    atomic_json(root / "analysis.json", summary)
    lines = [
        "# NVARC Qwen 2B matched-example TTT batch frontier",
        "",
        "| Arm | Batch | Updates/task | Exact | Macro cell | Mean final loss | "
        "TTT ex/s | TTT seconds | Peak train GiB | Decode seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        lines.append(
            f"| {arm['arm']} | {arm['train_batch_size']} | "
            f"{arm['optimizer_updates'] // arm['task_count']} | "
            f"{arm['exact_task_count']}/{arm['task_count']} | "
            f"{100 * arm['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{metric_text(arm['mean_final_loss'])} | "
            f"{metric_text(arm['ttt_examples_per_second'], 2)} | {arm['ttt_seconds']:.2f} | "
            f"{arm['max_ttt_peak_allocated_bytes'] / 2**30:.2f} | "
            f"{arm['decode_seconds']:.2f} |"
        )
    report_path = root / "analysis.md"
    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
