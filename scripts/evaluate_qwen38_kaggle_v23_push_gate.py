#!/usr/bin/env python3
"""Evaluate the preregistered terminal evidence gate for the Kaggle v23 notebook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _score_path(archive: Path) -> Path:
    candidates = [archive / "independent_score.json", archive / "run" / "independent_score.json"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"independent score missing beneath {archive}")


def _validated_score(archive: Path, role: str) -> dict[str, Any]:
    if not (archive / "AUDIT_COMPLETE").is_file():
        raise FileNotFoundError(f"{role}: AUDIT_COMPLETE missing beneath {archive}")
    score = _load(_score_path(archive))
    required = {
        "task_count": 15,
        "query_count": 25,
        "protocol_clean_tasks": 15,
        "successful_forbidden_executions": 0,
    }
    for key, expected in required.items():
        if score.get(key) != expected:
            raise ValueError(f"{role}: {key}={score.get(key)!r}, expected {expected!r}")
    if not score.get("task_time_complete"):
        raise ValueError(f"{role}: task times are incomplete")
    wall = float(score.get("orchestrator_wall_seconds") or 0)
    worker = float(score.get("task_time_sum_seconds") or 0)
    if wall <= 0 or worker <= 0:
        raise ValueError(f"{role}: non-positive time accounting")
    solved = int(score.get("fully_solved_tasks_top2") or 0)
    score = dict(score)
    score["fully_solved_tasks_top2_per_hour"] = solved * 3600.0 / wall
    score["official_top2_points_per_hour"] = (
        float(score.get("official_top2_points") or 0) * 3600.0 / wall
    )
    return score


def evaluate(
    plan: dict[str, Any],
    confirm_control: dict[str, Any],
    confirm_candidate: dict[str, Any],
    dev_control: dict[str, Any],
    dev_candidate: dict[str, Any],
) -> dict[str, Any]:
    gate = plan["push_gate"]
    confirm_worker_ratio = (
        float(confirm_candidate["task_time_sum_seconds"])
        / float(confirm_control["task_time_sum_seconds"])
    )
    confirm_quality = all(
        float(confirm_candidate[key]) >= float(confirm_control[key])
        for key in ("official_top2_points", "strict_top2_points")
    )
    confirm_speed = confirm_worker_ratio <= float(
        gate["maximum_confirm_task_worker_seconds_ratio"]
    )
    dev_point_floor = float(
        gate["maximum_dev_official_and_strict_point_loss_for_speed_path"]
    )
    dev_quality = all(
        float(dev_candidate[key]) >= float(dev_control[key])
        for key in ("official_top2_points", "strict_top2_points")
    )
    dev_speed_ratio = (
        float(dev_candidate["fully_solved_tasks_top2_per_hour"])
        / float(dev_control["fully_solved_tasks_top2_per_hour"])
        if float(dev_control["fully_solved_tasks_top2_per_hour"]) > 0
        else None
    )
    dev_speed_path = bool(
        dev_speed_ratio is not None
        and dev_speed_ratio
        >= float(gate["minimum_dev_fully_solved_tasks_per_hour_ratio_for_speed_path"])
        and all(
            float(dev_candidate[key]) >= float(dev_control[key]) - dev_point_floor
            for key in ("official_top2_points", "strict_top2_points")
        )
    )
    approved = confirm_quality and confirm_speed and (dev_quality or dev_speed_path)
    metric_keys = (
        "official_top1_points",
        "official_top2_points",
        "strict_top1_points",
        "strict_top2_points",
        "fully_solved_tasks_top1",
        "fully_solved_tasks_top2",
        "query_top1",
        "query_top2",
        "error_queries",
        "task_time_sum_seconds",
        "orchestrator_wall_seconds",
        "fully_solved_tasks_top2_per_hour",
        "official_top2_points_per_hour",
    )
    compact = lambda score: {key: score.get(key) for key in metric_keys}
    return {
        "protocol": "qwen38-kaggle-v23-terminal-push-gate-v1",
        "approved": approved,
        "decision": "push_exact_v23_candidate" if approved else "do_not_push_v23",
        "confirm": {
            "capped_pre24k_control": compact(confirm_control),
            "standard_noprecommit_candidate": compact(confirm_candidate),
            "candidate_worker_seconds_ratio": confirm_worker_ratio,
            "no_official_or_strict_loss": confirm_quality,
            "worker_seconds_reduction_gate": confirm_speed,
        },
        "dev": {
            "capped_pre24k_control": compact(dev_control),
            "standard_noprecommit_candidate": compact(dev_candidate),
            "candidate_fully_solved_per_hour_ratio": dev_speed_ratio,
            "no_official_or_strict_loss": dev_quality,
            "bounded_loss_speed_path": dev_speed_path,
        },
        "reliability": {
            "full_15_task_25_query_panels": True,
            "protocol_clean_tasks_each_arm": 15,
            "successful_forbidden_executions": 0,
            "independent_terminal_scores": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("docs/experiments/qwen38_kaggle_v23_standard_noprecommit_1200_plan_20260830.json"),
    )
    parser.add_argument("--confirm-control", type=Path, required=True)
    parser.add_argument("--confirm-candidate", type=Path, required=True)
    parser.add_argument("--dev-control", type=Path, required=True)
    parser.add_argument("--dev-candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-approved", action="store_true")
    args = parser.parse_args()
    report = evaluate(
        _load(args.plan),
        _validated_score(args.confirm_control, "confirm_control"),
        _validated_score(args.confirm_candidate, "confirm_candidate"),
        _validated_score(args.dev_control, "dev_control"),
        _validated_score(args.dev_candidate, "dev_candidate"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if (report["approved"] or not args.require_approved) else 2


if __name__ == "__main__":
    raise SystemExit(main())
