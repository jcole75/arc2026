#!/usr/bin/env python3
"""Score a prediction-only NVARC Qwen groupwise-TTT frontier host-side."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from analyze_nvarc_task_id_batch_frontier import candidate_accuracy
from nvarc_qwen_task_aug_embedding_ttt import atomic_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_submission(
    submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]
) -> dict[str, Any]:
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
                accuracy, shape_ok = candidate_accuracy(
                    submission[task_id][query_index].get(name), target
                )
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
    args = parse_args()
    root = args.run_root.resolve()
    if not (root / "FRONTIER_COMPLETE").is_file():
        raise FileNotFoundError("refusing to open labels before FRONTIER_COMPLETE")
    frozen = []
    for result_path in sorted(root.glob("*/result.json")):
        arm_root = result_path.parent
        config_path = arm_root / "config.json"
        submission_path = arm_root / "submission.json"
        if not (arm_root / "COMPLETE").is_file():
            raise FileNotFoundError(f"incomplete arm: {arm_root.name}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if "solutions" in config or result.get("score") is not None or result.get("score_receipt") is not None:
            raise ValueError(f"labels entered prediction arm: {arm_root.name}")
        if config.get("label_safety") != {
            "grouping_uses_labels": False,
            "predictions_finalized_before_external_scoring": True,
            "solutions_argument_supported": False,
            "test_outputs_read": False,
        }:
            raise ValueError(f"label-safety contract drift: {arm_root.name}")
        if sha256(submission_path) != result.get("submission_sha256"):
            raise ValueError(f"submission hash mismatch: {arm_root.name}")
        frozen.append(
            (
                arm_root.name,
                config,
                result,
                json.loads(submission_path.read_text(encoding="utf-8")),
                {
                    "config_sha256": sha256(config_path),
                    "result_sha256": sha256(result_path),
                    "submission_sha256": sha256(submission_path),
                },
            )
        )
    if not frozen:
        raise ValueError("no finalized prediction arms")

    # This is intentionally the first solutions read in this process.
    solutions_path = args.solutions.resolve()
    solutions = json.loads(solutions_path.read_text(encoding="utf-8"))
    records = []
    task_ids = frozen[0][2]["task_ids"]
    for arm, _config, result, submission, hashes in frozen:
        if result["task_ids"] != task_ids or set(submission) != set(task_ids):
            raise ValueError(f"task coverage/order drift: {arm}")
        groups = result["group_reports"]
        score = score_submission(submission, solutions, task_ids)
        total_examples = sum(int(group["training_examples"]) for group in groups)
        total_updates = sum(int(group["optimizer_steps"]) for group in groups)
        task_update_contributions = sum(
            int(group["optimizer_steps"]) * len(group["task_ids"])
            for group in groups
        )
        ttt_seconds = sum(float(group["ttt_seconds"]) for group in groups)
        decode_seconds = sum(float(group["decode_seconds"]) for group in groups)
        records.append(
            {
                "arm": arm,
                "mode": result["mode"],
                "prompt_enabled": result["prompt_enabled"],
                "task_group_size": result["task_group_size"],
                "physical_batch_size_full_group": result[
                    "physical_batch_size_full_group"
                ],
                "group_count": len(groups),
                "steps_per_group": result["steps_per_group"],
                "global_optimizer_updates": total_updates,
                "task_update_contributions": task_update_contributions,
                "training_examples": total_examples,
                "training_examples_per_task": result["training_examples_per_task"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "prompt_steps": result["prompt_steps"],
                "lora_learning_rate": result["lora_learning_rate"],
                "ttt_seconds": ttt_seconds,
                "ttt_examples_per_second": total_examples / ttt_seconds,
                "decode_seconds": decode_seconds,
                "peak_ttt_allocated_bytes": max(
                    int(group["ttt_peak_allocated_bytes"]) for group in groups
                ),
                "peak_decode_allocated_bytes": max(
                    int(group["decode_peak_allocated_bytes"]) for group in groups
                ),
                "mean_initial_group_loss": sum(float(group["initial_loss"]) for group in groups)
                / len(groups),
                "mean_final_group_loss": sum(float(group["final_loss"]) for group in groups)
                / len(groups),
                "score": score,
                "hashes": hashes,
            }
        )
    by_mode_group = {
        ("id" if record["prompt_enabled"] else "no_id", record["task_group_size"]): record
        for record in records
    }
    for record in records:
        family = "id" if record["prompt_enabled"] else "no_id"
        baseline = by_mode_group.get((family, 1))
        record["ttt_speedup_vs_group1"] = (
            baseline["ttt_seconds"] / record["ttt_seconds"] if baseline else None
        )
    summary = {
        "schema": "nvarc-qwen2b-groupwise-frontier-analysis-v1",
        "status": "complete",
        "run_root": str(root),
        "solutions": str(solutions_path),
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "task_ids": task_ids,
        "records": records,
    }
    atomic_json(root / "analysis.json", summary)
    lines = [
        "# NVARC Qwen 2B groupwise TTT frontier",
        "",
        "Every arm processes the same number of support examples per task. "
        "Labels were opened only after every prediction arm finalized.",
        "",
        "| Arm | Group | Batch | Global updates | Exact | Macro cell | TTT s | Speedup | Ex/s | Peak GiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in sorted(records, key=lambda row: (row["task_group_size"], row["prompt_enabled"])):
        score = record["score"]
        lines.append(
            f"| {record['arm']} | {record['task_group_size']} | "
            f"{record['physical_batch_size_full_group']} | {record['global_optimizer_updates']} | "
            f"{score['exact_task_count']}/{score['task_count']} | "
            f"{100 * score['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{record['ttt_seconds']:.2f} | {record['ttt_speedup_vs_group1']:.2f}x | "
            f"{record['ttt_examples_per_second']:.2f} | "
            f"{record['peak_ttt_allocated_bytes'] / 2**30:.2f} |"
        )
    (root / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
