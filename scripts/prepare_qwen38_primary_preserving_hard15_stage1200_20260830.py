#!/usr/bin/env python3
"""Prepare a difficulty-selected, primary-preserving ARC-2 hard15 panel.

The task list is frozen from the first 15 production-primary tasks that were
not fully solved.  That historical score is used only for panel construction;
the generated bundle contains no solution labels and the live model sees only
training pairs plus test inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TASK_IDS = [
    "221dfab4",
    "247ef758",
    "3dc255db",
    "409aa875",
    "446ef5d2",
    "4c416de3",
    "581f7754",
    "62593bfd",
    "78332cb0",
    "88bcf3b4",
    "9bbf930d",
    "abc82100",
    "b6f77b65",
    "c7f57c3e",
    "d35bdbdc",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid_sha256(grid: list[list[int]]) -> str:
    payload = json.dumps(grid, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--primary-root", type=Path, required=True)
    parser.add_argument("--primary-dashboard", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    challenges = json.loads(args.challenges.read_text())
    dashboard = json.loads(args.primary_dashboard.read_text())
    all_task_ids = list(challenges)
    if len(all_task_ids) != 30 or len(TASK_IDS) != 15 or len(set(TASK_IDS)) != 15:
        raise SystemExit("task-count contract failed")
    if any(task_id not in challenges for task_id in TASK_IDS):
        raise SystemExit("hard15 task absent from challenges")

    points = {row["task_id"]: float(row["top2_points"]) for row in dashboard["tasks"]}
    if any(points[task_id] >= 1.0 for task_id in TASK_IDS):
        raise SystemExit("hard15 contains a fully solved production-primary task")
    all_unsolved = [task_id for task_id in dashboard["selected_task_ids"] if points[task_id] < 1.0]
    if all_unsolved[:15] != TASK_IDS:
        raise SystemExit("hard15 is not the deterministic first 15 unsolved tasks")

    baseline: dict[str, list[dict[str, list[list[int]]]]] = {}
    candidates = []
    selected_queries = 0
    for task_id in all_task_ids:
        query_count = len(challenges[task_id]["test"])
        baseline[task_id] = [
            {"attempt_1": [[0]], "attempt_2": [[0]]} for _ in range(query_count)
        ]
        if task_id not in TASK_IDS:
            continue
        task_submission = json.loads((args.primary_root / task_id / "submission.json").read_text())
        rows = task_submission[task_id]
        if len(rows) != query_count:
            raise SystemExit(f"query mismatch for {task_id}")
        for test_index, row in enumerate(rows):
            attempt_1 = row["attempt_1"]
            if attempt_1 == [[0]]:
                raise SystemExit(f"missing primary candidate for {task_id}/{test_index}")
            baseline[task_id][test_index] = {
                "attempt_1": attempt_1,
                "attempt_2": [[0]],
            }
            candidates.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "attempt_1_sha256": grid_sha256(attempt_1),
                    "rows": len(attempt_1),
                    "cols": len(attempt_1[0]),
                }
            )
            selected_queries += 1

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    baseline_path = out / "baseline_primary_submission.json"
    write_json(baseline_path, baseline)

    panel = {
        "format_version": 1,
        "protocol": "arc2-label-free-paired-panels-v2",
        "selection_contract": (
            "Difficulty-selected diagnostic panel: deterministic first 15 tasks "
            "with frozen production-primary official top2_points below 1.0. "
            "Historical solution scores select the panel, but no solution labels "
            "are available to live generation. This is not an unbiased estimate."
        ),
        "source": {
            "path": str(args.challenges),
            "sha256": sha256(args.challenges),
            "task_count": len(all_task_ids),
        },
        "dev_task_ids": TASK_IDS,
        "task_count": 15,
        "query_count": selected_queries,
        "selection": "first 15 frozen production-primary tasks with official top2_points < 1.0",
        "selection_used_historical_solution_scores": True,
        "selection_used_solution_labels": True,
        "selection_used_solution_labels_for_live_generation": False,
        "unbiased_holdout_estimate": False,
        "generation_solution_file_available": False,
        "production_primary_dashboard_sha256": sha256(args.primary_dashboard),
    }
    panel_path = out / "hard15_panel.json"
    write_json(panel_path, panel)

    manifest = {
        "protocol": "qwen38-production-primary-hard15-baseline-v1",
        "task_ids": TASK_IDS,
        "task_count": 15,
        "query_count": selected_queries,
        "attempt_1_candidate_count": selected_queries,
        "attempt_2_placeholder_count": selected_queries,
        "solution_file_read_for_preparation": False,
        "historical_solution_score_used_for_panel_selection": True,
        "solution_file_read_for_generation": False,
        "difficulty_selected": True,
        "unbiased_holdout_estimate": False,
        "candidates": candidates,
        "input_sha256": {
            "challenges": sha256(args.challenges),
            "primary_dashboard": sha256(args.primary_dashboard),
            "panel": sha256(panel_path),
        },
        "output_sha256": sha256(baseline_path),
    }
    write_json(out / "baseline_primary_manifest.json", manifest)

    print(
        json.dumps(
            {
                "task_ids": TASK_IDS,
                "query_count": selected_queries,
                "baseline_sha256": sha256(baseline_path),
                "panel_sha256": sha256(panel_path),
                "manifest_sha256": sha256(out / "baseline_primary_manifest.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
