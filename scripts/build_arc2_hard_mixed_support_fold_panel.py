#!/usr/bin/env python3
"""Build a label-safe hard ARC-2 panel containing public-eval support folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_cells(grid: list[list[int]]) -> int:
    return len(grid) * len(grid[0])


def visible_cells(task: dict) -> int:
    return sum(
        grid_cells(pair["input"]) + (grid_cells(pair["output"]) if "output" in pair else 0)
        for part in ("train", "test")
        for pair in task[part]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval_out/qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907",
    )
    args = parser.parse_args()

    train_path = ROOT / "data/arc-agi-2_training_challenges.json"
    train_solutions_path = ROOT / "data/arc-agi-2_training_solutions.json"
    eval_path = ROOT / "data/arc-agi-2_evaluation_challenges.json"
    hard_manifest_path = (
        ROOT / "eval_out/qwen38_27b_hard_training_teacher_v1_20260907/data/split_manifest.json"
    )
    gate_manifest_path = (
        ROOT / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907/data/split_manifest.json"
    )

    training = json.loads(train_path.read_text())
    training_solutions = json.loads(train_solutions_path.read_text())
    evaluation = json.loads(eval_path.read_text())
    hard_manifest = json.loads(hard_manifest_path.read_text())
    gate_manifest = json.loads(gate_manifest_path.read_text())

    holdout30 = set(gate_manifest["excluded_holdout30_ids"])
    gate15 = set(gate_manifest["development_ids"])
    eligible_eval = [
        task_id
        for task_id, task in evaluation.items()
        if task_id not in holdout30 and task_id not in gate15 and len(task["train"]) >= 3
    ]
    eval_ids = sorted(eligible_eval, key=lambda task_id: (-visible_cells(evaluation[task_id]), task_id))[:8]

    train_ids = []
    for task_id in hard_manifest["task_ids"]:
        if task_id not in eval_ids:
            train_ids.append(task_id)
        if len(train_ids) == 8:
            break
    assert len(eval_ids) == len(train_ids) == 8
    assert not set(eval_ids) & set(train_ids)

    challenges: dict[str, dict] = {}
    solutions: dict[str, list[list[list[int]]]] = {}
    provenance: dict[str, dict] = {}

    for task_id in train_ids:
        task = training[task_id]
        challenges[task_id] = task
        solutions[task_id] = training_solutions[task_id]
        provenance[task_id] = {
            "source_split": "public_training",
            "construction": "original query with host-only public-training solution",
            "visible_cells": visible_cells(task),
        }

    for task_id in eval_ids:
        task = evaluation[task_id]
        fold_index = max(
            range(len(task["train"])),
            key=lambda i: (
                grid_cells(task["train"][i]["input"]) + grid_cells(task["train"][i]["output"]),
                -i,
            ),
        )
        held = task["train"][fold_index]
        challenges[task_id] = {
            "train": [pair for i, pair in enumerate(task["train"]) if i != fold_index],
            "test": [{"input": held["input"]}],
        }
        solutions[task_id] = [held["output"]]
        provenance[task_id] = {
            "source_split": "public_evaluation",
            "construction": "leave-one-support-pair-out; original evaluation queries omitted",
            "held_out_support_index": fold_index,
            "original_support_pair_count": len(task["train"]),
            "original_visible_cells": visible_cells(task),
        }

    challenges = {task_id: challenges[task_id] for task_id in sorted(challenges)}
    solutions = {task_id: solutions[task_id] for task_id in sorted(solutions)}
    provenance = {task_id: provenance[task_id] for task_id in sorted(provenance)}

    data_dir = args.output / "data"
    scoring_dir = args.output / "local_scoring"
    data_dir.mkdir(parents=True, exist_ok=False)
    scoring_dir.mkdir()
    challenge_out = data_dir / "challenges.json"
    solution_out = scoring_dir / "solutions.json"
    challenge_out.write_text(json.dumps(challenges, indent=2) + "\n")
    solution_out.write_text(json.dumps(solutions, indent=2) + "\n")

    split = {
        "schema": "arc2-hard-mixed16-support-fold-v1",
        "role": "hard method-development stress panel; not an official public-evaluation score",
        "task_ids": list(challenges),
        "public_training_ids": sorted(train_ids),
        "public_evaluation_support_fold_ids": sorted(eval_ids),
        "excluded_holdout30_ids": sorted(holdout30),
        "excluded_official_eval15_ids": sorted(gate15),
        "selection": "8 largest unused hard public-training tasks plus 8 largest eligible public-evaluation tasks with at least 3 support pairs",
        "selection_uses_evaluation_query_answers": False,
        "original_evaluation_queries_present": False,
        "remote_challenge_contains_outputs_for_test_queries": False,
        "evaluation_support_fold_policy": "hold out the largest support pair by input-plus-output cells; deterministic earliest-index tie break",
        "provenance": provenance,
        "source_sha256": {
            "public_training_challenges": sha256(train_path),
            "public_training_solutions": sha256(train_solutions_path),
            "public_evaluation_challenges": sha256(eval_path),
            "hard_training_manifest": sha256(hard_manifest_path),
            "official_eval15_manifest": sha256(gate_manifest_path),
        },
    }
    (data_dir / "split_manifest.json").write_text(json.dumps(split, indent=2) + "\n")
    (data_dir / "empty_baseline.json").write_text(
        json.dumps(
            {
                task_id: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in task["test"]]
                for task_id, task in challenges.items()
            },
            indent=2,
        )
        + "\n"
    )
    plan = {
        "schema": "qwen35-9b-reasoning-distill-hard-mixed16-v1",
        "status": "panel_frozen_not_queued",
        "objective": "Measure distilled OpenCode on substantially harder, evaluation-distribution tasks before the next training decision.",
        "panel_task_count": 16,
        "composition": {"public_training": 8, "public_evaluation_support_folds": 8},
        "label_safety": {
            "evaluation_query_answers_used": False,
            "original_evaluation_queries_present": False,
            "evaluation_support_outputs_available_to_model": False,
            "host_only_scoring_file_deployed_to_gh200": False,
        },
        "interpretation": "Development stress test only; public-evaluation support-fold scores are not official evaluation scores.",
    }
    (args.output / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
    remote_checksum_paths = [
        "PLAN.json",
        "data/challenges.json",
        "data/empty_baseline.json",
        "data/split_manifest.json",
    ]
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{sha256(args.output / name)}  {name}\n" for name in remote_checksum_paths)
    )
    (args.output / "LOCAL_SCORING_SHA256SUMS").write_text(
        f"{sha256(solution_out)}  local_scoring/solutions.json\n"
    )


if __name__ == "__main__":
    main()
