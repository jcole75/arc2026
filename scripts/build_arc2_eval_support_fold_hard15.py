#!/usr/bin/env python3
"""Build a hard ARC-2 development panel from public-eval support folds."""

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
        grid_cells(pair["input"])
        + (grid_cells(pair["output"]) if "output" in pair else 0)
        for part in ("train", "test")
        for pair in task[part]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval_out/arc2_eval_support_fold_hard15_v1_20260907",
    )
    args = parser.parse_args()

    eval_path = ROOT / "data/arc-agi-2_evaluation_challenges.json"
    eval15_manifest_path = (
        ROOT
        / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907/data/split_manifest.json"
    )
    prior_stress_manifest_path = (
        ROOT
        / "eval_out/qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907/data/split_manifest.json"
    )
    evaluation = json.loads(eval_path.read_text())
    eval15_manifest = json.loads(eval15_manifest_path.read_text())
    prior_stress_manifest = json.loads(prior_stress_manifest_path.read_text())

    holdout30 = set(eval15_manifest["excluded_holdout30_ids"])
    official_eval15 = set(eval15_manifest["development_ids"])
    prior_support_folds = set(prior_stress_manifest["public_evaluation_support_fold_ids"])
    excluded = holdout30 | official_eval15 | prior_support_folds
    eligible = [
        task_id
        for task_id, task in evaluation.items()
        if task_id not in excluded and len(task["train"]) >= 3
    ]
    selected = sorted(
        eligible, key=lambda task_id: (-visible_cells(evaluation[task_id]), task_id)
    )[:15]
    assert len(selected) == 15

    challenges: dict[str, dict] = {}
    solutions: dict[str, list[list[list[int]]]] = {}
    provenance: dict[str, dict] = {}
    for task_id in selected:
        task = evaluation[task_id]
        fold_index = max(
            range(len(task["train"])),
            key=lambda index: (
                grid_cells(task["train"][index]["input"])
                + grid_cells(task["train"][index]["output"]),
                -index,
            ),
        )
        held = task["train"][fold_index]
        challenges[task_id] = {
            "train": [pair for index, pair in enumerate(task["train"]) if index != fold_index],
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
        "schema": "arc2-eval-support-fold-hard15-v1",
        "role": "hard evaluation-distribution method-development panel; not an official public-evaluation score",
        "task_ids": list(challenges),
        "source_split": "public_evaluation",
        "excluded_holdout30_ids": sorted(holdout30),
        "excluded_official_eval15_ids": sorted(official_eval15),
        "excluded_prior_support_fold_ids": sorted(prior_support_folds),
        "eligible_count_after_exclusions": len(eligible),
        "selection": "15 largest eligible public-evaluation tasks with at least 3 support pairs",
        "selection_uses_evaluation_query_answers": False,
        "original_evaluation_queries_present": False,
        "remote_challenge_contains_outputs_for_test_queries": False,
        "support_fold_policy": "hold out the largest support pair by input-plus-output cells; deterministic earliest-index tie break",
        "provenance": provenance,
        "source_sha256": {
            "public_evaluation_challenges": sha256(eval_path),
            "official_eval15_manifest": sha256(eval15_manifest_path),
            "prior_stress_manifest": sha256(prior_stress_manifest_path),
        },
    }
    split_out = data_dir / "split_manifest.json"
    split_out.write_text(json.dumps(split, indent=2) + "\n")
    baseline_out = data_dir / "empty_baseline.json"
    baseline_out.write_text(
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
        "schema": "arc2-eval-support-fold-hard15-v1",
        "status": "panel_frozen_not_queued",
        "objective": "Use difficult evaluation-distribution support folds as the primary development gate for the next solver iteration.",
        "panel_task_count": 15,
        "composition": {"public_evaluation_support_folds": 15},
        "label_safety": {
            "evaluation_query_answers_used": False,
            "original_evaluation_queries_present": False,
            "held_out_support_outputs_available_to_model": False,
            "host_only_scoring_file_deployed_to_gh200": False,
        },
        "interpretation": "Development stress score only; it is not an official public-evaluation score.",
        "use": "Run after the current frozen concise-9B chain; require improvement here before another real public-evaluation run.",
    }
    plan_out = args.output / "PLAN.json"
    plan_out.write_text(json.dumps(plan, indent=2) + "\n")
    remote_paths = [plan_out, challenge_out, baseline_out, split_out]
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.relative_to(args.output)}\n" for path in remote_paths)
    )
    (args.output / "LOCAL_SCORING_SHA256SUMS").write_text(
        f"{sha256(solution_out)}  local_scoring/solutions.json\n"
    )


if __name__ == "__main__":
    main()
