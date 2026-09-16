#!/usr/bin/env python3
"""Freeze prior terminal evidence for the added all-multi-test task cohort."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.json"
OUTPUT = ROOT / "docs/experiments/opencode_c15_multi_only_added_task_history_20260915.json"
TREATMENT_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
MATCHED_SOLVER_RUN_IDS = {
    "opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260917_pair_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(prep: dict, score_paths: list[Path],
            matched_solver_run_ids: set[str] | None = None) -> dict:
    matched_solver_run_ids = MATCHED_SOLVER_RUN_IDS if matched_solver_run_ids is None else matched_solver_run_ids
    retained = set(prep["retained_source_multi_test_task_ids"])
    added = [task_id for task_id in prep["task_ids"] if task_id not in retained]
    observations = {task_id: [] for task_id in added}
    sources = []
    for score_path in sorted(score_paths):
        if score_path.parent.name == TREATMENT_ID:
            continue
        terminal_path = score_path.parent / "OBSERVER_TERMINAL.json"
        if not terminal_path.is_file():
            continue
        score = json.loads(score_path.read_text())
        used = False
        for row in score.get("task_rows", []):
            task_id = row.get("task_id")
            if task_id not in observations:
                continue
            observations[task_id].append({
                "run_id": score_path.parent.name,
                "complete": bool(row.get("complete")),
                "query_count": int(row.get("query_count") or 0),
                "top2_hits": int(row.get("top2_hits") or 0),
            })
            used = True
        if used:
            sources.append({
                "run_id": score_path.parent.name,
                "host_score_sha256": sha(score_path),
                "observer_terminal_sha256": sha(terminal_path),
            })
    rows = []
    for task_id in added:
        values = observations[task_id]
        complete = [value for value in values if value["complete"]]
        rows.append({
            "task_id": task_id,
            "prior_terminal_panel_appearances": len(values),
            "prior_returned_observations": len(complete),
            "prior_censored_observations": len(values) - len(complete),
            "prior_returned_query_opportunities": sum(v["query_count"] for v in complete),
            "prior_top2_correct_outputs": sum(v["top2_hits"] for v in complete),
        })
    matched_values = [
        value for values in observations.values() for value in values
        if value["run_id"] in matched_solver_run_ids
    ]
    matched_complete = [value for value in matched_values if value["complete"]]
    return {
        "added_task_count": len(added),
        "tasks_with_prior_terminal_panel_exposure": sum(
            row["prior_terminal_panel_appearances"] > 0 for row in rows
        ),
        "tasks_with_prior_returned_observations": sum(
            row["prior_returned_observations"] > 0 for row in rows
        ),
        "prior_terminal_panel_task_observations": sum(
            row["prior_terminal_panel_appearances"] for row in rows
        ),
        "prior_returned_task_observations": sum(
            row["prior_returned_observations"] for row in rows
        ),
        "prior_censored_task_observations": sum(
            row["prior_censored_observations"] for row in rows
        ),
        "prior_returned_query_opportunities": sum(
            row["prior_returned_query_opportunities"] for row in rows
        ),
        "prior_top2_correct_outputs": sum(
            row["prior_top2_correct_outputs"] for row in rows
        ),
        "matched_full_rescue_on_history": {
            "run_ids": sorted(matched_solver_run_ids),
            "panel_task_observations": len(matched_values),
            "returned_task_observations": len(matched_complete),
            "censored_task_observations": len(matched_values) - len(matched_complete),
            "returned_query_opportunities": sum(v["query_count"] for v in matched_complete),
            "top2_correct_outputs": sum(v["top2_hits"] for v in matched_complete),
        },
        "rows": rows,
        "source_runs": sources,
    }


def main() -> None:
    prep = json.loads(PREP.read_text())
    history = collect(prep, list((ROOT / "eval_out").glob("*/HOST_SCORE.json")))
    payload = {
        "schema": "opencode-c15-multi-only-added-task-prior-history-v1",
        "status": "frozen_prestart_retrospective_risk_audit",
        "generated_unix": time.time(),
        "treatment_run_id": TREATMENT_ID,
        **history,
        "query_labels_deployed": False,
        "selection_changed_after_history_review": False,
        "interpretation": (
            "The label-free panel was already frozen and queued before this audit. Prior outcomes "
            "show cohort risk but do not alter task membership or live scheduling. Repeated task-run "
            "observations are correlated and do not estimate independent task success probability."
        ),
        "preparation_sha256": sha(PREP),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
