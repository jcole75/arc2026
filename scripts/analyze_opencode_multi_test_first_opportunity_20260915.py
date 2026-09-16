#!/usr/bin/env python3
"""Compare label-free initial-wave opportunity for the frozen allocation arm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
PREPARATION = ROOT / "docs/experiments/opencode_c15_multi_test_first_preparation_20260915.json"
OUTPUT = ROOT / "docs/experiments/opencode_c15_multi_test_first_opportunity_20260915.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_cells(grid) -> int:
    return sum(len(row) for row in grid)


def visible_cells(task: dict) -> int:
    return (
        sum(grid_cells(pair["input"]) + grid_cells(pair["output"])
            for pair in task["train"])
        + sum(grid_cells(pair["input"]) for pair in task["test"])
    )


def wave_summary(task_ids: list[str], challenges: dict) -> dict:
    return {
        "task_count": len(task_ids),
        "multi_test_task_count": sum(len(challenges[task_id]["test"]) > 1
                                     for task_id in task_ids),
        "test_output_opportunities": sum(len(challenges[task_id]["test"])
                                         for task_id in task_ids),
        "serialized_challenge_chars": sum(
            len(json.dumps(challenges[task_id], separators=(",", ":")))
            for task_id in task_ids
        ),
        "visible_grid_cells": sum(visible_cells(challenges[task_id]) for task_id in task_ids),
    }


def build() -> dict:
    preparation = json.loads(PREPARATION.read_text())
    control_bundle = Path(preparation["control_bundle"])
    treatment_bundle = Path(preparation["treatment_bundle"])
    challenges_path = control_bundle / "challenges.json"
    control_order_path = control_bundle / "task_order_manifest.json"
    treatment_order_path = treatment_bundle / "task_order_manifest.json"
    challenges = json.loads(challenges_path.read_text())
    control_order = json.loads(control_order_path.read_text())["task_ids"]
    treatment_order = json.loads(treatment_order_path.read_text())["task_ids"]
    concurrency = int(preparation["concurrency"])
    control = wave_summary(control_order[:concurrency], challenges)
    treatment = wave_summary(treatment_order[:concurrency], challenges)
    opportunity_delta = (treatment["test_output_opportunities"]
                         - control["test_output_opportunities"])
    return {
        "schema": "opencode-multi-test-first-opportunity-v1",
        "status": "label_free_frozen_order_analysis_not_score_evidence",
        "generated_unix": time.time(),
        "control_run_id": preparation["control_run_id"],
        "treatment_run_id": preparation["treatment_run_id"],
        "concurrency": concurrency,
        "panel_task_count": preparation["task_count"],
        "panel_query_count": preparation["query_count"],
        "control_initial_wave": control,
        "treatment_initial_wave": treatment,
        "initial_test_output_opportunity_delta": opportunity_delta,
        "initial_test_output_opportunity_ratio": (
            treatment["test_output_opportunities"] / control["test_output_opportunities"]
        ),
        "initial_serialized_challenge_char_ratio": (
            treatment["serialized_challenge_chars"] / control["serialized_challenge_chars"]
        ),
        "initial_visible_grid_cell_ratio": (
            treatment["visible_grid_cells"] / control["visible_grid_cells"]
        ),
        "multi_test_tasks_moved_into_initial_wave": (
            treatment["multi_test_task_count"] - control["multi_test_task_count"]
        ),
        "labels_scores_and_outcomes_read": False,
        "interpretation": (
            "At c15 the policy moves the four multi-test tasks outside the challenge-order "
            "initial wave ahead of four single-test tasks. This exposes four additional test "
            "outputs immediately without increasing initial serialized task volume; it is an "
            "opportunity measure, not a predicted score gain."
        ),
        "source_sha256": {
            "preparation": sha256(PREPARATION),
            "challenges": sha256(challenges_path),
            "control_order": sha256(control_order_path),
            "treatment_order": sha256(treatment_order_path),
        },
    }


def main() -> None:
    payload = build()
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
