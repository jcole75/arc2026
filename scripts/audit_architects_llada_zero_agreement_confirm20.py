#!/usr/bin/env python3
"""Independently audit the hard20 zero-shot-agreement early-stop arm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:  # noqa: PLR0912,PLR0915 - fail-closed audit is explicit
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--reference-archive", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load(args.plan)
    run = load(args.candidate_root / "run" / "run.json")
    reference_run = load(args.reference_archive / "run" / "run" / "run.json")
    score = load(args.score)
    task_ids = plan["panel"]["task_ids"]
    step0 = load(args.candidate_root / "run" / "submission_step_0.json")
    step16 = load(args.candidate_root / "run" / "submission_step_16.json")
    reference_step0_path = (
        args.reference_archive / "run" / "run" / "submission_step_0.json"
    )
    reference_step16_path = (
        args.reference_archive / "run" / "run" / "submission_step_16.json"
    )
    reference_step0 = load(reference_step0_path)
    reference_step16 = load(reference_step16_path)

    failures: list[str] = []
    promotion_failures: list[str] = []
    if run.get("status") != "complete":
        failures.append("candidate status is not complete")
    if run.get("task_ids") != task_ids or run.get("query_count") != 20:
        failures.append("candidate panel dimensions drifted")
    if run.get("query_labels_used_for_training") is not False:
        failures.append("candidate used query labels")
    if run.get("early_stop_on_zero_shot_agreement") is not True:
        failures.append("candidate early-stop flag is not true")
    if reference_run.get("task_ids") != task_ids:
        failures.append("reference panel differs")
    if step0 != reference_step0:
        failures.append("candidate step0 predictions differ from reference")
    if step16 != reference_step16:
        promotion_failures.append("candidate step16 predictions differ from reference")

    reports = {row["task_id"]: row for row in run.get("task_reports", [])}
    if set(reports) != set(task_ids):
        failures.append("candidate task report set differs from plan")
    agreement_ids: list[str] = []
    disagreement_ids: list[str] = []
    for task_id in task_ids:
        row = reports.get(task_id)
        if row is None:
            continue
        checkpoints = row.get("checkpoints", [])
        checkpoint_steps = [int(item["step"]) for item in checkpoints]
        zero = next((item for item in checkpoints if int(item["step"]) == 0), None)
        if zero is None:
            failures.append(f"{task_id}: missing zero-shot checkpoint")
            continue
        queries = zero["inference"]["queries"]
        agrees = bool(queries) and all(int(query["unique_candidates"]) == 1 for query in queries)
        if agrees:
            agreement_ids.append(task_id)
            if row.get("early_stopped") is not True:
                failures.append(f"{task_id}: agreement did not early-stop")
            if row.get("training") != []:
                failures.append(f"{task_id}: early-stopped task trained")
            if checkpoint_steps != [0, 16]:
                failures.append(f"{task_id}: reused checkpoint shape drift")
            if step16[task_id] != step0[task_id]:
                failures.append(f"{task_id}: early-stop did not reuse zero-shot output")
        else:
            disagreement_ids.append(task_id)
            if row.get("early_stopped") is not False:
                failures.append(f"{task_id}: disagreement incorrectly early-stopped")
            if len(row.get("training", [])) != 16:
                failures.append(f"{task_id}: disagreement did not execute TTT16")
            if checkpoint_steps != [0, 16]:
                failures.append(f"{task_id}: disagreement checkpoints drifted")

    declared = run.get("early_stopped_task_ids", [])
    if declared != agreement_ids:
        failures.append("declared early-stop task IDs differ from recomputed agreement IDs")

    candidate_wall = float(run["wall_seconds"])
    reference_wall = float(reference_run["wall_seconds"])
    saved = reference_wall - candidate_wall
    reference_score = load(args.reference_archive / "run" / "independent_score.json")
    candidate_exact = set(score["exact_top2_task_ids"])
    reference_exact = set(reference_score["exact_top2_task_ids"])
    score_preserved = (
        score["official_top1_points"] == reference_score["official_top1_points"]
        and score["official_top2_points"] == reference_score["official_top2_points"]
        and candidate_exact == reference_exact
    )
    if not score_preserved:
        promotion_failures.append("official score or exact solved-task set differs from reference")
    report = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "promotion_pass": not promotion_failures,
        "promotion_failures": promotion_failures,
        "label_safe": run.get("query_labels_used_for_training") is False,
        "task_count": len(task_ids),
        "query_count": int(run["query_count"]),
        "agreement_task_ids": agreement_ids,
        "agreement_tasks": len(agreement_ids),
        "agreement_fraction": len(agreement_ids) / len(task_ids),
        "disagreement_task_ids": disagreement_ids,
        "disagreement_tasks": len(disagreement_ids),
        "all_disagreements_executed_ttt16": all(
            len(reports[task_id].get("training", [])) == 16
            for task_id in disagreement_ids
        ),
        "step0_predictions_match_reference": step0 == reference_step0,
        "step16_predictions_match_reference": step16 == reference_step16,
        "official_score_and_exact_task_set_preserved": score_preserved,
        "exact_top2_task_ids_gained": sorted(candidate_exact - reference_exact),
        "exact_top2_task_ids_lost": sorted(reference_exact - candidate_exact),
        "candidate_wall_seconds": candidate_wall,
        "reference_wall_seconds": reference_wall,
        "wall_seconds_saved": saved,
        "wall_fraction_saved": saved / reference_wall if reference_wall else 0.0,
        "speedup": reference_wall / candidate_wall if candidate_wall else None,
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "fully_solved_tasks_top2": score["fully_solved_tasks_top2"],
        "query_hits_top2": score["query_hits_top2"],
        "candidate_step0_sha256": sha256(
            args.candidate_root / "run" / "submission_step_0.json"
        ),
        "candidate_step16_sha256": sha256(
            args.candidate_root / "run" / "submission_step_16.json"
        ),
        "reference_step0_sha256": sha256(reference_step0_path),
        "reference_step16_sha256": sha256(reference_step16_path),
        "reference_manifest_sha256": sha256(
            args.reference_archive / "SHA256SUMS"
        ),
    }
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if failures:
        raise SystemExit("; ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
