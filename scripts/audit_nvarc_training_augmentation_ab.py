#!/usr/bin/env python3
"""Independently score and seal a matched NVARC training-augmentation A/B gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

from audit_nvarc93k_llada_positive3_gate import (
    atomic_json,
    load,
    score,
    seal_archive,
    sha256,
    validate_nvarc_run,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-speedup", type=float, default=1.15)
    return parser.parse_args()


def _subset(value: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
    return {task_id: value[task_id] for task_id in task_ids}


def main() -> int:
    args = parse_args()
    task_ids = [value.strip() for value in args.task_ids.split(",") if value.strip()]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("task IDs must be nonempty and unique")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    for root in (args.baseline_run, args.candidate_run):
        if not (root / "COMPLETE").is_file() or not (root / "summary.json").is_file():
            raise FileNotFoundError(f"incomplete NVARC run: {root}")

    challenges_all = load(args.challenges)
    challenges = _subset(challenges_all, task_ids)
    for task_id, task in challenges.items():
        if any(set(row) != {"input"} for row in task.get("test") or []):
            raise ValueError(f"{task_id}: challenge contains a test label")

    summaries = {
        "baseline": load(args.baseline_run / "summary.json"),
        "candidate": load(args.candidate_run / "summary.json"),
    }
    for arm, summary in summaries.items():
        failures = validate_nvarc_run(summary, challenges, task_ids)
        if failures:
            raise RuntimeError(f"{arm} source run invalid: {failures}")

    submissions = {
        "baseline": _subset(load(args.baseline_run / "submission.json"), task_ids),
        "candidate": _subset(load(args.candidate_run / "submission.json"), task_ids),
    }
    # Solutions are opened only after both candidate sets and protocol checks are frozen.
    solutions = _subset(load(args.solutions), task_ids)
    scores = {arm: score(value, solutions, task_ids) for arm, value in submissions.items()}
    baseline_wall = float(summaries["baseline"]["elapsed_seconds"])
    candidate_wall = float(summaries["candidate"]["elapsed_seconds"])
    speedup = baseline_wall / candidate_wall
    quality_noninferior = bool(
        scores["candidate"]["official_top2_points"]
        >= scores["baseline"]["official_top2_points"]
        and scores["candidate"]["query_hits_top2"] >= scores["baseline"]["query_hits_top2"]
        and len(scores["candidate"]["exact_top2_task_ids"])
        >= len(scores["baseline"]["exact_top2_task_ids"])
    )
    report = {
        "schema_version": "nvarc-training-augmentation-ab-v1",
        "status": "AUDITED",
        "panel_role": "development-only speed and noninferiority gate",
        "task_ids": task_ids,
        "generation_used_test_labels": False,
        "offline_scorer_used_test_labels": True,
        "arms": {
            arm: {
                "train_aug_count": int(summaries[arm]["train_aug_count"]),
                "elapsed_seconds": float(summaries[arm]["elapsed_seconds"]),
                "score": scores[arm],
            }
            for arm in ("baseline", "candidate")
        },
        "speed": {
            "speedup": speedup,
            "minimum_speedup": args.minimum_speedup,
        },
        "promotion_gate": {
            "approved_for_confirm8": bool(quality_noninferior and speedup >= args.minimum_speedup),
            "quality_noninferior": quality_noninferior,
            "speed_threshold_passed": speedup >= args.minimum_speedup,
            "production_change_requires_confirm8": True,
        },
        "sources": {
            "baseline_submission_sha256": sha256(args.baseline_run / "submission.json"),
            "candidate_submission_sha256": sha256(args.candidate_run / "submission.json"),
            "baseline_summary_sha256": sha256(args.baseline_run / "summary.json"),
            "candidate_summary_sha256": sha256(args.candidate_run / "summary.json"),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
        },
    }
    args.output_dir.mkdir(parents=True)
    for arm, value in submissions.items():
        atomic_json(args.output_dir / f"{arm}_submission.json", value)
        shutil.copy2(
            (args.baseline_run if arm == "baseline" else args.candidate_run) / "summary.json",
            args.output_dir / f"{arm}_summary.json",
        )
    atomic_json(args.output_dir / "report.json", report)
    seal_archive(args.output_dir)
    print(json.dumps(report["promotion_gate"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
