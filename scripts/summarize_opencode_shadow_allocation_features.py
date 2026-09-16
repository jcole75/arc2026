#!/usr/bin/env python3
"""Summarize sealed shadow-feature files without treating repeats as new tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable


def load_unique(paths: list[Path]) -> dict[str, tuple[Path, dict[str, Any]]]:
    runs: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("schema") != "opencode-shadow-allocation-features-v1":
            raise ValueError(f"unexpected feature schema: {path}")
        run_id = value.get("run_id")
        if not isinstance(run_id, str):
            raise ValueError(f"missing run_id: {path}")
        if run_id in runs:
            prior_path, prior = runs[run_id]
            if prior != value:
                raise ValueError(f"conflicting duplicate run {run_id}: {prior_path}, {path}")
            continue
        runs[run_id] = (path, value)
    return runs


def summarize(paths: list[Path]) -> dict[str, Any]:
    runs = load_unique(paths)
    rows = [
        (run_id, row)
        for run_id, (_, run) in runs.items()
        for row in run["rows"]
        if row["features"]["solver_progress_training_only"]["record_available"]
    ]
    unique_task_count = len({row["task_id"] for _, row in rows})

    def group(key: Callable[[str, dict[str, Any]], Any]) -> dict[str, Any]:
        groups: dict[str, dict[str, Any]] = {}
        for run_id, row in rows:
            label = str(key(run_id, row))
            bucket = groups.setdefault(label, {
                "task_run_records": 0, "top2_hits": 0,
                "query_outputs": 0, "completed": 0,
            })
            host = row["retrospective_host_only"]
            bucket["task_run_records"] += 1
            bucket["top2_hits"] += host["top2_hits"]
            bucket["query_outputs"] += host["query_count"]
            bucket["completed"] += int(host["complete"])
        for bucket in groups.values():
            bucket["top2_output_rate"] = (
                bucket["top2_hits"] / bucket["query_outputs"]
                if bucket["query_outputs"] else None
            )
        return groups

    def pre_rescue_time_bucket(_: str, row: dict[str, Any]) -> str:
        stage = row["features"]["solver_progress_training_only"]["pre_rescue_solver_stage"]
        if stage is None or stage.get("elapsed_seconds") is None:
            return "missing"
        seconds = stage["elapsed_seconds"]
        if seconds <= 300:
            return "<=300"
        if seconds <= 900:
            return "301-900"
        return ">900"

    repairs = [
        row for _, row in rows
        if row["retrospective_action"].get("first_candidate_repair_ran")
        and isinstance(row["retrospective_action"].get("first_candidate_repair_seconds"),
                       (int, float))
    ]
    repair_seconds = [
        float(row["retrospective_action"]["first_candidate_repair_seconds"])
        for row in repairs
    ]
    repair_curve = []
    for threshold in (60, 120, 300, 600, 900, 1200, 1800, 2700):
        observed_by = [
            row for row in repairs
            if row["retrospective_action"]["first_candidate_repair_seconds"] <= threshold
        ]
        observed_after = [row for row in repairs if row not in observed_by]
        repair_curve.append({
            "threshold_seconds": threshold,
            "completed_repair_records_by_threshold": len(observed_by),
            "top2_hits_from_those_records": sum(
                row["retrospective_host_only"]["top2_hits"] for row in observed_by
            ),
            "observed_repair_seconds_from_those_records": sum(
                row["retrospective_action"]["first_candidate_repair_seconds"]
                for row in observed_by
            ),
            "later_completed_repair_records": len(observed_after),
            "top2_hits_from_later_completed_records": sum(
                row["retrospective_host_only"]["top2_hits"] for row in observed_after
            ),
        })

    return {
        "schema": "opencode-shadow-allocation-feature-inventory-v2",
        "generated_unix": time.time(),
        "run_count": len(runs),
        "unique_task_count": unique_task_count,
        "task_run_record_count": len(rows),
        "first_candidate_boundary_available_count": sum(
            row["features"]["solver_progress_training_only"]
            ["first_candidate_boundary"]["available"] for _, row in rows
        ),
        "first_candidate_training_pass_count": sum(
            row["features"]["solver_progress_training_only"]
            ["first_candidate_boundary"]["training_passed"] is True for _, row in rows
        ),
        "training_diagnostic_available_count": sum(
            row["retrospective_action"]["first_observed_training_diagnostic"]["available"]
            for _, row in rows
        ),
        "pre_rescue_token_count_available": sum(
            (row["features"]["solver_progress_training_only"]
             ["pre_rescue_solver_stage"] or {}).get("total_tokens") is not None
            for _, row in rows
        ),
        "total_top2_hits_observed": sum(
            row["retrospective_host_only"]["top2_hits"] for _, row in rows
        ),
        "total_query_outputs_for_recorded_tasks": sum(
            row["retrospective_host_only"]["query_count"] for _, row in rows
        ),
        "descriptive_groups": {
            "first_candidate_training_passed": group(
                lambda _, row: row["features"]["solver_progress_training_only"]
                ["first_candidate_boundary"]["training_passed"]
            ),
            "post_action_training_ok": group(
                lambda _, row: (row["retrospective_action"]
                                ["post_repair_host_execution"] or {}).get("training_ok")
            ),
            "rescue_ran": group(
                lambda _, row: row["retrospective_action"]["rescue_ran"]
            ),
            "diagnostic_class": group(
                lambda _, row: row["retrospective_action"]
                ["first_observed_training_diagnostic"]["classification"]
            ),
            "pre_rescue_seconds_bucket": group(pre_rescue_time_bucket),
        },
        "observed_completed_repair_duration": {
            "task_run_records": len(repairs),
            "unique_tasks": len({row["task_id"] for row in repairs}),
            "top2_hits": sum(row["retrospective_host_only"]["top2_hits"] for row in repairs),
            "minimum_seconds": min(repair_seconds) if repair_seconds else None,
            "median_seconds": statistics.median(repair_seconds) if repair_seconds else None,
            "mean_seconds": statistics.mean(repair_seconds) if repair_seconds else None,
            "maximum_seconds": max(repair_seconds) if repair_seconds else None,
            "observed_completion_curve": repair_curve,
            "causal_timeout_estimate": False,
            "limitation": (
                "Only completed repairs appear here; censored repairs and contention changes are "
                "missing, so the curve cannot estimate a timeout policy counterfactually."
            ),
        },
        "inputs": [
            {
                "run_id": run_id,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "recorded_task_count": run["recorded_task_count"],
            }
            for run_id, (path, run) in sorted(runs.items())
        ],
        "decision": "do_not_fit_or_deploy_a_selector_from_this_inventory",
        "reason": (
            f"Only {unique_task_count} unique exposed development tasks; repeated task-run rows "
            "are not independent tasks and action assignment was not randomized at each decision boundary."
        ),
        "next_evidence": (
            "Capture the same label-safe rows prospectively across 150-200 distinct development "
            "tasks with randomized stop versus extra-compute actions and task-disjoint validation."
        ),
        "correction": (
            "Post-repair host execution and solver_source_initial occur after rescue/repair in this "
            "harness and are action outcomes, not first-candidate decision features."
        ),
        "query_labels_deployed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = summarize(args.features)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        key: result[key] for key in (
            "run_count", "unique_task_count", "task_run_record_count",
            "first_candidate_boundary_available_count",
        )
    }, sort_keys=True))


if __name__ == "__main__":
    main()
