#!/usr/bin/env python3
"""Compare task-solvability ranking with output-utility-aware admission."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/qwen27_selfassess_yesno_public30_result_20260919.json"
OUTPUT = ROOT / "docs/experiments/qwen27_selfassess_output_utility_20260919.json"


def main() -> int:
    source = json.loads(SOURCE.read_text())
    rows = [row for row in source["tasks_ranked"] if row["attempt_exposures"] > 0]
    policies = {
        "yes_fraction": lambda row: (-row["yes_fraction"], row["task_id"]),
        "yes_fraction_times_query_count": lambda row: (
            -(row["yes_fraction"] * row["query_count"]),
            -row["yes_fraction"],
            row["task_id"],
        ),
        "multi_test_first_then_yes": lambda row: (
            -row["query_count"],
            -row["yes_fraction"],
            row["task_id"],
        ),
    }
    comparisons = {}
    for name, key in policies.items():
        selected = sorted(rows, key=key)[:15]
        comparisons[name] = {
            "selected_tasks": 15,
            "visible_query_opportunities": sum(row["query_count"] for row in selected),
            "ever_solved_tasks": sum(bool(row["ever_solved"]) for row in selected),
            "repeated_fast_tasks": sum(bool(row["repeatedly_solved_within_1200s"]) for row in selected),
            "historical_solve_exposures": sum(row["solve_exposures"] for row in selected),
            "historical_correct_outputs": sum(row["correct_outputs"] for row in selected),
            "task_ids": [row["task_id"] for row in selected],
        }
    yes_ids = set(comparisons["yes_fraction"]["task_ids"])
    for value in comparisons.values():
        value["overlap_with_yes_fraction_top15"] = len(yes_ids & set(value["task_ids"]))
    payload = {
        "schema": "qwen27-selfassess-output-utility-retrospective-v1",
        "status": "complete_posthoc_exploratory",
        "source": str(SOURCE),
        "historically_observed_tasks": len(rows),
        "selection_size": 15,
        "comparisons": comparisons,
        "prospective_third_panel_opportunities": {
            "yesno8_treatment_first15": 20,
            "multi_test_first_control_first15": 28,
            "treatment_opportunity_ratio": 20 / 28,
        },
        "interpretation": (
            "A task-solvability score can reduce correct-output opportunity by favoring one-output tasks. "
            "This posthoc result may motivate a frozen output-utility treatment on a new panel, but cannot "
            "change or rescue the active prospective comparison."
        ),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
