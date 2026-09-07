#!/usr/bin/env python3
"""Offline hidden-label scorer for task-specific nested-LOO TTT/AIRV4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.score_qwen38_light_ttt_airv import _score_arm  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run = json.loads(args.run.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    solutions = json.loads(args.solutions.read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise ValueError("generator run is not complete")
    required_contract = {
        "query_labels_used_for_training": False,
        "solution_file_argument_supported": False,
        "outer_heldout_demo_used_for_adaptation": False,
        "final_refit_occurs_after_budget_selection": True,
    }
    for key, expected in required_contract.items():
        if protocol.get(key) is not expected:
            raise ValueError(f"protocol contract failed: {key}")
    if run.get("query_labels_used_for_training") is not False:
        raise ValueError("run lacks the label-safe marker")
    task_ids = [str(value) for value in protocol.get("task_ids") or []]
    if not task_ids:
        raise ValueError("protocol has no task ids")
    arms = run.get("arms") or {}
    if set(arms) != {"base_airv4", "nested_loo_airv4"}:
        raise ValueError("expected exactly base_airv4 and nested_loo_airv4")

    base = _score_arm(arms["base_airv4"], task_ids, solutions, 0.0)
    nested = _score_arm(arms["nested_loo_airv4"], task_ids, solutions, 0.0)
    gained = sorted(set(nested["exact_top2_task_ids"]) - set(base["exact_top2_task_ids"]))
    lost = sorted(set(base["exact_top2_task_ids"]) - set(nested["exact_top2_task_ids"]))
    nested_seconds = float(arms["nested_loo_airv4"].get("elapsed_seconds", 0.0) or 0.0)
    projected_seconds = nested_seconds * 15 / len(task_ids)
    report = {
        "status": "passed",
        "protocol": "qwen38-task-specific-nested-loo-ttt-airv4-offline-score-v1",
        "query_labels_used_for_training": False,
        "base_airv4": base,
        "nested_loo_airv4": nested,
        "delta_official_top1": nested["official_top1"] - base["official_top1"],
        "delta_official_top2": nested["official_top2"] - base["official_top2"],
        "gained_exact_top2_task_ids": gained,
        "lost_exact_top2_task_ids": lost,
        "selected_budgets": {
            task_id: int(run["tasks"][task_id]["selected_budget"]) for task_id in task_ids
        },
        "nested_total_seconds": nested_seconds,
        "projected_nested_seconds_for_15_tasks": projected_seconds,
        "promote": (
            (nested["official_top2"] > base["official_top2"] or bool(gained))
            and not lost
            and projected_seconds <= 7200
            and nested["official_top2_points_per_hour"]
            >= base["official_top2_points_per_hour"]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
