#!/usr/bin/env python3
"""Audit the two-task LLaDA zero-shot-agreement early-stop smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


TASKS = ("task_85", "task_100")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(submission: dict[str, Any], solutions: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for task_id in TASKS:
        predictions = submission[task_id]
        answers = solutions[task_id]
        if len(predictions) != len(answers):
            raise ValueError(f"{task_id}: query count mismatch")
        hits = [
            prediction.get("attempt_1") == answer
            or prediction.get("attempt_2") == answer
            for prediction, answer in zip(predictions, answers, strict=True)
        ]
        rows.append(
            {
                "task_id": task_id,
                "query_hits": sum(hits),
                "query_count": len(hits),
                "official_points": sum(hits) / len(hits),
                "exact": all(hits),
            }
        )
    return {
        "official_points": sum(row["official_points"] for row in rows),
        "exact_tasks": sum(row["exact"] for row in rows),
        "query_hits": sum(row["query_hits"] for row in rows),
        "query_count": sum(row["query_count"] for row in rows),
        "tasks": rows,
    }


def report_by_id(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["task_id"]): row for row in run["task_reports"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate_run_path = args.candidate_root / "run.json"
    reference_run_path = args.reference_root / "run.json"
    candidate_run = load(candidate_run_path)
    reference_run = load(reference_run_path)
    candidate_zero_path = args.candidate_root / "submission_step_0.json"
    candidate_final_path = args.candidate_root / "submission_step_16.json"
    reference_zero_path = args.reference_root / "submission_step_0.json"
    reference_final_path = args.reference_root / "submission_step_16.json"
    candidate_zero = load(candidate_zero_path)
    candidate_final = load(candidate_final_path)
    reference_zero = load(reference_zero_path)
    reference_final = load(reference_final_path)
    solutions = load(args.solutions)
    control_run = None
    control_zero = None
    control_final = None
    if args.control_root is not None:
        control_run = load(args.control_root / "run.json")
        control_zero = load(args.control_root / "submission_step_0.json")
        control_final = load(args.control_root / "submission_step_16.json")

    candidate_reports = report_by_id(candidate_run)
    reference_reports = report_by_id(reference_run)
    checks = {
        "candidate_complete": candidate_run.get("status") == "complete",
        "candidate_exact_tasks": candidate_run.get("task_ids") == list(TASKS),
        "query_labels_unused": candidate_run.get("query_labels_used_for_training") is False,
        "early_stop_enabled": candidate_run.get("early_stop_on_zero_shot_agreement") is True,
        "only_task85_early_stopped": candidate_run.get("early_stopped_task_ids") == ["task_85"],
        "task85_has_no_training": candidate_reports["task_85"].get("training") == [],
        "task100_has_16_training_steps": len(candidate_reports["task_100"].get("training", [])) == 16,
        "task85_zero_matches_reference": candidate_zero["task_85"] == reference_zero["task_85"],
        "task85_final_reuses_zero": candidate_final["task_85"] == candidate_zero["task_85"],
        "task100_zero_matches_reference": candidate_zero["task_100"] == reference_zero["task_100"],
        "task100_final_matches_reference": candidate_final["task_100"] == reference_final["task_100"],
    }
    checkpoint85 = candidate_reports["task_85"]["checkpoints"]
    checks["task85_reuse_receipt"] = (
        [int(row["step"]) for row in checkpoint85] == [0, 16]
        and checkpoint85[1].get("reused_from_step") == 0
        and checkpoint85[1].get("reason") == "all_query_candidates_agree"
    )
    if control_run is not None and control_zero is not None and control_final is not None:
        control_reports = report_by_id(control_run)
        checks.update(
            {
                "control_complete": control_run.get("status") == "complete",
                "control_exact_task": control_run.get("task_ids") == ["task_85"],
                "control_early_stop_disabled": (
                    control_run.get("early_stop_on_zero_shot_agreement") is False
                    and control_run.get("early_stopped_task_ids") == []
                ),
                "control_has_16_training_steps": len(
                    control_reports["task_85"].get("training", [])
                )
                == 16,
                "control_zero_matches_reference": (
                    control_zero["task_85"] == reference_zero["task_85"]
                ),
                "control_final_matches_reference": (
                    control_final["task_85"] == reference_final["task_85"]
                ),
            }
        )
    if not all(checks.values()):
        raise SystemExit(f"audit checks failed: {checks}")

    task85_candidate_seconds = float(candidate_reports["task_85"]["wall_seconds"])
    task85_reference_seconds = float(reference_reports["task_85"]["wall_seconds"])
    if control_run is not None:
        task85_control_seconds = float(
            report_by_id(control_run)["task_85"]["wall_seconds"]
        )
    else:
        task85_control_seconds = task85_reference_seconds
    result = {
        "format_version": 1,
        "status": "passed",
        "protocol": "matched deterministic zero-shot agreement early-stop audit",
        "checks": checks,
        "candidate_scores": {
            "step_0": score(candidate_zero, solutions),
            "step_16": score(candidate_final, solutions),
        },
        "reference_scores": {
            "step_0": score(reference_zero, solutions),
            "step_16": score(reference_final, solutions),
        },
        "task85_time": {
            "candidate_early_stop_seconds": task85_candidate_seconds,
            "matched_control_full_ttt16_seconds": task85_control_seconds,
            "saved_seconds": task85_control_seconds - task85_candidate_seconds,
            "saved_fraction": 1.0 - task85_candidate_seconds / task85_control_seconds,
            "cross_host_reference_full_ttt16_seconds": task85_reference_seconds,
            "comparison_is_same_host": control_run is not None,
        },
        "candidate_wall_seconds": candidate_run["wall_seconds"],
        "inputs": {
            "candidate_run_sha256": sha256(candidate_run_path),
            "candidate_step0_sha256": sha256(candidate_zero_path),
            "candidate_step16_sha256": sha256(candidate_final_path),
            "reference_run_sha256": sha256(reference_run_path),
            "reference_step0_sha256": sha256(reference_zero_path),
            "reference_step16_sha256": sha256(reference_final_path),
            "solutions_sha256": sha256(args.solutions),
        },
        "decision": (
            "Promote only as an optional, label-free compute shortcut. Agreement is not a "
            "correctness gate; disagreements still execute the full frozen TTT schedule."
        ),
    }
    if args.control_root is not None:
        result["inputs"].update(
            {
                "control_run_sha256": sha256(args.control_root / "run.json"),
                "control_step0_sha256": sha256(
                    args.control_root / "submission_step_0.json"
                ),
                "control_step16_sha256": sha256(
                    args.control_root / "submission_step_16.json"
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "task85_time": result["task85_time"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
