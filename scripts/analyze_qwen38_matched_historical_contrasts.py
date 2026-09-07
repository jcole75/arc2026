#!/usr/bin/env python3
"""Analyze matched OpenCode configuration contrasts and task stability.

This is a retrospective scorer.  It never feeds labels into generation and it
does not claim that task IDs or historical solve frequencies are deployable
hidden-test routing features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any


PANEL_SHA = "25d8e2428be581ccc1430c6ad68868af43ade680a21bfca0edaf48cfc543d99e"

CONTRASTS = (
    (
        "rolling_host_a_pre24_to_pre32_c15",
        "grouped-gh200a-rolling-confirm15-pre24k-c15-20260827",
        "grouped-gh200a-rolling-confirm15-pre32k-c15-20260827",
    ),
    (
        "rolling_host_b_pre24_to_pre32_c15",
        "grouped-gh200b-rolling-confirm15-pre24k-c15-20260827",
        "grouped-gh200b-rolling-confirm15-pre32k-c15-20260827",
    ),
    (
        "coverage_host_a_pre28_to_pre32_xhigh_c8",
        "grouped-gh200a-coverage1h-pre28k-xhigh-c8-holdout15-20260828",
        "grouped-gh200a-coverage1h-pre32k-xhigh-c8-holdout15-20260828",
    ),
    (
        "bounded_host_b_code30_to_code32_c8",
        "grouped-gh200b-codeonly-phase2-bounded8k-code30k-holdout15-20260829",
        "grouped-gh200b-bounded8k-code32k-holdout15-20260829",
    ),
    (
        "bounded_host_b_code30_default_to_stage3000",
        "grouped-gh200b-codeonly-phase2-bounded8k-code30k-holdout15-20260829",
        "grouped-gh200b-codeonly-phase2-bounded8k-code30k-stage3000-holdout15-20260829",
    ),
    (
        "bounded_host_a_code32_stage1800_to_stage3000",
        "grouped-gh200a-codeonly-phase2-bounded8k-code32k-stage1800-holdout15-20260829",
        "grouped-gh200a-codeonly-phase2-bounded8k-code32k-stage3000-holdout15-20260829",
    ),
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_run(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "run",
            "official_top2_points",
            "fully_solved_tasks_top2",
            "query_hits_top2",
            "wall_seconds",
            "points_per_hour",
            "solves_per_hour",
            "errors",
            "exact_top2_task_ids",
        )
    }


def contrast(name: str, left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_exact = set(left["exact_top2_task_ids"])
    right_exact = set(right["exact_top2_task_ids"])
    union = left_exact | right_exact
    return {
        "name": name,
        "left": summarize_run(left),
        "right": summarize_run(right),
        "delta_right_minus_left": {
            "official_top2_points": right["official_top2_points"]
            - left["official_top2_points"],
            "fully_solved_tasks_top2": right["fully_solved_tasks_top2"]
            - left["fully_solved_tasks_top2"],
            "query_hits_top2": right["query_hits_top2"] - left["query_hits_top2"],
            "wall_seconds": right["wall_seconds"] - left["wall_seconds"],
            "points_per_hour": right["points_per_hour"] - left["points_per_hour"],
            "solves_per_hour": right["solves_per_hour"] - left["solves_per_hour"],
            "errors": right["errors"] - left["errors"],
        },
        "gained_exact_task_ids": sorted(right_exact - left_exact),
        "lost_exact_task_ids": sorted(left_exact - right_exact),
        "exact_jaccard": len(left_exact & right_exact) / len(union) if union else 1.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = load(args.frontier)
    panel = payload["panels"][PANEL_SHA]
    rows = panel["runs"]
    by_name = {row["run"]: row for row in rows}
    missing = sorted(
        name
        for _label, left, right in CONTRASTS
        for name in (left, right)
        if name not in by_name
    )
    if missing:
        raise ValueError(f"missing frozen runs: {missing}")

    contrasts = [
        contrast(label, by_name[left], by_name[right])
        for label, left, right in CONTRASTS
    ]
    context_contrasts = contrasts[:4]
    time_cap_contrasts = contrasts[4:]

    task_ids = panel["task_ids"]
    task_stability = []
    for task_id in task_ids:
        solved = [row for row in rows if task_id in row["exact_top2_task_ids"]]
        task_stability.append(
            {
                "task_id": task_id,
                "exact_runs": len(solved),
                "eligible_runs": len(rows),
                "exact_rate": len(solved) / len(rows),
                "solving_run_ids": [row["run"] for row in solved],
            }
        )
    task_stability.sort(key=lambda row: (-row["exact_rate"], row["task_id"]))

    output = {
        "format_version": 1,
        "status": "complete_retrospective",
        "protocol": (
            "offline matched-panel contrasts over immutable terminal dashboards; "
            "labels are used only for retrospective scoring"
        ),
        "warning": (
            "Run names identify intended historical settings but do not erase other runtime "
            "or stochastic differences. Historical task solve frequency is suitable for "
            "designing discriminative public experiments, never for hidden task-ID routing."
        ),
        "inputs": {
            "frontier": str(args.frontier),
            "frontier_sha256": sha256(args.frontier),
            "panel_sha256": PANEL_SHA,
            "run_count": len(rows),
            "task_count": len(task_ids),
        },
        "context_ceiling_contrasts": context_contrasts,
        "context_ceiling_vote": {
            "right_quality_wins": sum(
                row["delta_right_minus_left"]["official_top2_points"] > 0
                for row in context_contrasts
            ),
            "ties": sum(
                row["delta_right_minus_left"]["official_top2_points"] == 0
                for row in context_contrasts
            ),
            "right_quality_losses": sum(
                row["delta_right_minus_left"]["official_top2_points"] < 0
                for row in context_contrasts
            ),
            "right_speed_wins": sum(
                row["delta_right_minus_left"]["wall_seconds"] < 0
                for row in context_contrasts
            ),
            "median_official_delta": statistics.median(
                row["delta_right_minus_left"]["official_top2_points"]
                for row in context_contrasts
            ),
            "median_wall_delta_seconds": statistics.median(
                row["delta_right_minus_left"]["wall_seconds"]
                for row in context_contrasts
            ),
        },
        "time_cap_contrasts": time_cap_contrasts,
        "task_stability": task_stability,
        "task_stability_summary": {
            "never_exact": sum(row["exact_runs"] == 0 for row in task_stability),
            "rare_lt_20pct": sum(row["exact_rate"] < 0.2 for row in task_stability),
            "discriminative_20_to_80pct": sum(
                0.2 <= row["exact_rate"] <= 0.8 for row in task_stability
            ),
            "easy_gt_80pct": sum(row["exact_rate"] > 0.8 for row in task_stability),
        },
        "decision": {
            "context": (
                "The four closest context contrasts are split; retain 32K because the newer "
                "c8 bounded comparisons win quality, but do not treat context alone as causal."
            ),
            "time_cap": (
                "Longer caps can recover quality, but compare exact gained/lost tasks and "
                "solves/hour rather than assuming monotonic benefit."
            ),
            "experiment_panels": (
                "Use 20-80% historical-solve tasks for discriminative setting gates; easy "
                "controls inflate scores and never-solved tasks waste small gates."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "context_ceiling_vote": output["context_ceiling_vote"],
                "task_stability_summary": output["task_stability_summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
