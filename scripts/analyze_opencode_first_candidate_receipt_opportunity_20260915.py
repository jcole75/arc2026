#!/usr/bin/env python3
"""Quantify the label-safe opportunity for the prepared verifier receipt pair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs/experiments/opencode_shadow_allocation_feature_inventory_20260915.json"
BOUNDARY_AUDIT = ROOT / "docs/experiments/opencode_rescue_event_boundary_audit_20260915.json"
REQUEST_COST = ROOT / "docs/experiments/opencode_rescue_feedback_request_cost_20260915.json"
PREPARATION = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_pair_preparation_20260915.json"
OUTPUT = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_opportunity_20260915.json"

FULL_RESCUE_RUN_IDS = {
    "opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260915_replication_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_onoff_on_seed20260916_replication_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260917_pair_20260915_v1",
    "opencode_rlm27_ctx65k_n30_c15_transfer_on_seed20260918_pair_20260915_v1",
}


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows_by_run: dict[str, list[dict]]) -> dict:
    returned = []
    for run_id in sorted(FULL_RESCUE_RUN_IDS):
        returned.extend(
            (run_id, row) for row in rows_by_run.get(run_id, [])
            if row["features"]["solver_progress_training_only"].get("record_available") is True
        )
    boundaries = [
        (run_id, row) for run_id, row in returned
        if row["features"]["solver_progress_training_only"]
        ["first_candidate_boundary"].get("available") is True
    ]
    failed = [
        (run_id, row) for run_id, row in boundaries
        if row["features"]["solver_progress_training_only"]
        ["first_candidate_boundary"].get("training_passed") is False
    ]
    passed = [item for item in boundaries if item not in failed]
    return {
        "full_rescue_run_count": len(FULL_RESCUE_RUN_IDS),
        "returned_task_records": len(returned),
        "distinct_returned_tasks": len({row["task_id"] for _, row in returned}),
        "first_candidate_boundaries": len(boundaries),
        "distinct_tasks_with_first_candidate_boundary": len(
            {row["task_id"] for _, row in boundaries}
        ),
        "failed_first_candidate_records": len(failed),
        "distinct_tasks_with_failed_first_candidate": len(
            {row["task_id"] for _, row in failed}
        ),
        "passed_first_candidate_records": len(passed),
        "failed_boundary_fraction_of_returned_records": (
            len(failed) / len(returned) if returned else None
        ),
        "failed_boundary_fraction_of_candidate_boundaries": (
            len(failed) / len(boundaries) if boundaries else None
        ),
        "failed_boundary_repair_records": sum(
            bool(row["retrospective_action"].get("first_candidate_repair_ran"))
            for _, row in failed
        ),
        "failed_boundary_query_opportunities": sum(
            int(row["retrospective_host_only"].get("query_count") or 0)
            for _, row in failed
        ),
        "failed_boundary_later_top2_correct_outputs": sum(
            int(row["retrospective_host_only"].get("top2_hits") or 0)
            for _, row in failed
        ),
    }


def main() -> None:
    inventory = read(INVENTORY)
    rows_by_run = {}
    source_paths = []
    for item in inventory.get("inputs", []):
        run_id = item.get("run_id")
        if run_id not in FULL_RESCUE_RUN_IDS:
            continue
        path = ROOT / str(item["path"])
        data = read(path)
        rows_by_run[run_id] = data.get("rows") or []
        source_paths.append({
            "run_id": run_id,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
        })
    if set(rows_by_run) != FULL_RESCUE_RUN_IDS:
        raise RuntimeError("missing a required full-rescue shadow feature source")
    summary = summarize(rows_by_run)
    boundary = read(BOUNDARY_AUDIT)
    request_cost = read(REQUEST_COST)
    preparation = read(PREPARATION)
    if (
        boundary.get("repairs_with_prior_host_training_check") != 19
        or boundary.get("first_action_reran_tests") != 15
        or preparation.get("status") != "prepared_locally_not_uploaded_not_queued_not_scored"
    ):
        raise RuntimeError("receipt opportunity inputs changed")
    payload = {
        "schema": "opencode-c15-first-candidate-receipt-opportunity-v1",
        "status": "retrospective_mechanism_evidence_not_score_prediction",
        "generated_unix": time.time(),
        "full_rescue_run_ids": sorted(FULL_RESCUE_RUN_IDS),
        **summary,
        "detailed_repair_audit": {
            "repair_entries": boundary["repairs_with_prior_host_training_check"],
            "first_action_reran_tests": boundary["first_action_reran_tests"],
            "first_action_reran_tests_fraction": boundary[
                "first_action_reran_tests_fraction"
            ],
            "test_rerun_model_input_tokens": boundary[
                "rerun_test_only_input_tokens"
            ],
            "test_rerun_model_output_tokens": boundary[
                "rerun_test_only_output_tokens"
            ],
            "test_rerun_model_total_tokens": (
                boundary["rerun_test_only_input_tokens"]
                + boundary["rerun_test_only_output_tokens"]
            ),
            "matched_http_request_count": len(request_cost.get("matches") or []),
            "matched_http_request_seconds": sum(
                float(row["duration_seconds"])
                for row in request_cost.get("matches") or []
            ),
        },
        "decision": "retain_prepared_pair_after_frozen_allocation_and_all_multi_screen",
        "falsifying_test": (
            "A frozen receipt-disabled/receipt-enabled pair must reduce feedback-only reruns "
            "and whole-panel charged work without reducing correct top-2 outputs per charged hour."
        ),
        "limits": [
            "Later host-scored outputs show the affected paths are valuable, not that the receipt caused them.",
            "HTTP request durations overlap other work and are not additive panel wall time.",
            "Repeated task records are correlated and exposed development evidence.",
            "No query label or prior outcome is used by the prepared treatment at inference time.",
        ],
        "source_paths": source_paths,
        "input_sha256": {
            "inventory": sha(INVENTORY),
            "boundary_audit": sha(BOUNDARY_AUDIT),
            "request_cost": sha(REQUEST_COST),
            "preparation": sha(PREPARATION),
        },
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
