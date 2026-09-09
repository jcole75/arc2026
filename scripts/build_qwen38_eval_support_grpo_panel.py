#!/usr/bin/env python3
"""Build disjoint public-evaluation support folds for 27B GRPO rollouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval_out/qwen38_27b_eval_support_grpo_v1_20260907"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cells(grid: list[list[int]]) -> int:
    return len(grid) * len(grid[0])


def visible(task: dict) -> int:
    return sum(cells(pair["input"]) + cells(pair["output"]) for pair in task["train"])


def main() -> None:
    source_path = ROOT / "data/arc-agi-2_evaluation_challenges.json"
    eval15_path = ROOT / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907/data/split_manifest.json"
    mixed_path = ROOT / "eval_out/qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907/data/split_manifest.json"
    gate_path = ROOT / "eval_out/arc2_eval_support_fold_hard15_v1_20260907/data/split_manifest.json"
    source = json.loads(source_path.read_text())
    eval15 = json.loads(eval15_path.read_text())
    mixed = json.loads(mixed_path.read_text())
    gate = json.loads(gate_path.read_text())
    holdout30 = set(eval15["excluded_holdout30_ids"])
    real_eval15 = set(eval15["development_ids"])
    mixed8 = set(mixed["public_evaluation_support_fold_ids"])
    validation15 = set(gate["task_ids"])
    excluded = holdout30 | real_eval15 | mixed8 | validation15
    eligible = sorted(set(source) - excluded, key=lambda task_id: (-visible(source[task_id]), task_id))
    selected = eligible[:32]
    assert len(selected) == 32 and not set(selected) & excluded

    challenges = {}
    solutions = {}
    provenance = {}
    for task_id in selected:
        task = source[task_id]
        fold = max(
            range(len(task["train"])),
            key=lambda i: (cells(task["train"][i]["input"]) + cells(task["train"][i]["output"]), -i),
        )
        held = task["train"][fold]
        challenges[task_id] = {
            "train": [pair for i, pair in enumerate(task["train"]) if i != fold],
            "test": [{"input": held["input"]}],
        }
        solutions[task_id] = [held["output"]]
        provenance[task_id] = {
            "source_split": "public_evaluation",
            "held_out_support_index": fold,
            "support_pair_count": len(task["train"]),
            "original_evaluation_queries_present": False,
            "original_support_visible_cells": visible(task),
        }

    data = OUT / "data"
    data.mkdir(parents=True, exist_ok=False)
    challenge_path = data / "evaluation_support_challenges.json"
    solution_path = data / "host_only_support_solutions.json"
    challenge_path.write_text(json.dumps(challenges, indent=2) + "\n")
    solution_path.write_text(json.dumps(solutions, indent=2) + "\n")
    forbidden = {
        task_id: source[task_id]
        for task_id in sorted(excluded)
    }
    forbidden_path = data / "forbidden_evaluation_tasks.json"
    forbidden_path.write_text(json.dumps(forbidden, indent=2) + "\n")
    split = {
        "schema": "qwen38-27b-eval-support-grpo-v1",
        "source": "ARC-AGI-2 public evaluation support pairs",
        "task_ids": selected,
        "selection": "32 largest remaining tasks by support-pair visible cells",
        "eligible_task_count": len(eligible),
        "excluded_holdout30_ids": sorted(holdout30),
        "excluded_real_eval15_ids": sorted(real_eval15),
        "excluded_prior_mixed_support_ids": sorted(mixed8),
        "excluded_hard15_validation_ids": sorted(validation15),
        "evaluation_query_answers_read": False,
        "original_evaluation_queries_present": False,
        "held_out_support_outputs_visible_to_model": False,
        "provenance": provenance,
        "source_sha256": digest(source_path),
    }
    split_path = data / "split_manifest.json"
    split_path.write_text(json.dumps(split, indent=2) + "\n")
    plan = {
        "schema": "qwen38-27b-eval-support-grpo-v1",
        "status": "rollouts_ready",
        "objective": "Create execution-reward signal from difficult evaluation-distribution support folds before validating on the disjoint hard15 panel.",
        "rollouts": {"model": "unadapted Qwen3.8-27B", "groups": 32, "samples_per_group": 4, "concurrency": 30},
        "validation": "frozen hard evaluation-support-fold 15, disjoint by task ID",
        "label_safety": {
            "public_evaluation_query_answers_used": False,
            "original_evaluation_queries_present": False,
            "held_out_support_outputs_used_only_by_host_reward": True,
            "holdout30_used": False,
        },
    }
    plan_path = OUT / "PLAN.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    paths = [plan_path, challenge_path, solution_path, forbidden_path, split_path]
    (OUT / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.relative_to(OUT)}\n" for path in paths))


if __name__ == "__main__":
    main()
