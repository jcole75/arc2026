#!/usr/bin/env python3
"""Seal the all-multi-test throughput screen against its selected predecessor."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

try:
    from opencode_matched_time_observations import summarize_curve
    from report_opencode_rescue_pair_20260915 import summarize
    from report_opencode_c15_rescue_transfer30_pair_20260915 import deadline_audit
except ModuleNotFoundError:
    from scripts.opencode_matched_time_observations import summarize_curve
    from scripts.report_opencode_rescue_pair_20260915 import summarize
    from scripts.report_opencode_c15_rescue_transfer30_pair_20260915 import deadline_audit


ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preparation_20260915.json"
DISPATCH = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_dispatch_20260915.json"
PREREG = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_preregistration_20260915.json"
OUT = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_result_20260915.json"
OUT_MD = ROOT / "docs/experiments/opencode_c15_multi_only_preserve_current_result_20260915.md"
RUN_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1"
SOURCE_ID = "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1"


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_rate(run: dict) -> float:
    return float(run["top2_correct_outputs"]) * 3600 / float(run["charged_seconds"])


def output_coverage(run: dict) -> dict:
    rows = list(run["task_rows"].values())
    denominator = int(run["query_count"])
    returned = sum(int(row["query_count"]) for row in rows if row["complete"])
    top1 = int(run["top1_correct_outputs"])
    top2 = int(run["top2_correct_outputs"])
    contributions = sorted(
        (
            {"task_id": task_id, "top2_hits": int(row.get("top2_hits") or 0)}
            for task_id, row in run["task_rows"].items()
        ),
        key=lambda row: (-row["top2_hits"], row["task_id"]),
    )
    largest = contributions[0] if contributions else {"task_id": None, "top2_hits": 0}
    return {
        "denominator_outputs": denominator,
        "returned_outputs": returned,
        "censored_outputs": denominator - returned,
        "top1_correct_outputs": top1,
        "top2_correct_outputs": top2,
        "top1_fraction_of_all_outputs": top1 / denominator,
        "top2_fraction_of_all_outputs": top2 / denominator,
        "top2_fraction_of_returned_outputs": top2 / returned if returned else None,
        "top1_fully_solved_tasks": int(run["top1_fully_solved_tasks"]),
        "top2_fully_solved_tasks": int(run["top2_fully_solved_tasks"]),
        "largest_top2_task_contributor": largest,
        "top2_correct_outputs_after_removing_largest_contributor": top2 - largest["top2_hits"],
    }


def common_task_comparison(treatment: dict, source: dict, common_ids: list[str]) -> dict:
    if len(common_ids) != 12 or len(set(common_ids)) != 12:
        raise RuntimeError("expected 12 unique retained tasks")
    rows = []
    for task_id in common_ids:
        left = treatment["task_rows"][task_id]
        right = source["task_rows"][task_id]
        if left["query_count"] != right["query_count"]:
            raise RuntimeError(f"query-count mismatch for {task_id}")
        rows.append({
            "task_id": task_id,
            "query_count": left["query_count"],
            "treatment_complete": left["complete"],
            "source_complete": right["complete"],
            "treatment_top2_hits": int(left.get("top2_hits") or 0),
            "source_top2_hits": int(right.get("top2_hits") or 0),
            "top2_hit_delta": int(left.get("top2_hits") or 0) - int(right.get("top2_hits") or 0),
        })
    denominator = sum(int(row["query_count"]) for row in rows)
    return {
        "task_count": 12,
        "query_count": denominator,
        "treatment_top2_correct_outputs": sum(row["treatment_top2_hits"] for row in rows),
        "source_top2_correct_outputs": sum(row["source_top2_hits"] for row in rows),
        "treatment_complete_tasks": sum(bool(row["treatment_complete"]) for row in rows),
        "source_complete_tasks": sum(bool(row["source_complete"]) for row in rows),
        "rows": rows,
    }


def main() -> None:
    if OUT.exists() or OUT_MD.exists():
        raise FileExistsError("all-multi-test result already exists")
    prep, dispatch, prereg = read(PREP), read(DISPATCH), read(PREREG)
    if (prep.get("treatment_run_id") != RUN_ID
            or prep.get("source_run_id") != SOURCE_ID
            or prep.get("query_count") != 63
            or len(prep.get("retained_source_multi_test_task_ids") or []) != 12
            or dispatch.get("status") != "requeued_directly_behind_reverse_random_not_scored"
            or (dispatch.get("run") or {}).get("run_id") != RUN_ID
            or dispatch.get("preparation_sha256") != sha(PREP)
            or prereg.get("status") != "frozen_before_treatment_started"
            or prereg.get("treatment_run_id") != RUN_ID
            or prereg.get("treatment_started_at_freeze") is not False
            or prereg.get("preparation_sha256") != sha(PREP)
            or prereg.get("dispatch_sha256") != sha(DISPATCH)
            or prep.get("query_labels_deployed") is not False
            or dispatch.get("query_labels_deployed") is not False):
        raise RuntimeError("preparation or dispatch contract changed")
    treatment = summarize(RUN_ID, expected_query_count=63)
    source = summarize(SOURCE_ID, expected_query_count=43)
    common = common_task_comparison(
        treatment, source, prep["retained_source_multi_test_task_ids"]
    )
    treatment_coverage = output_coverage(treatment)
    source_coverage = output_coverage(source)
    treatment_rate, source_rate = output_rate(treatment), output_rate(source)
    rate_ratio = treatment_rate / source_rate if source_rate > 0 else None
    record_rate = float(prereg["record_reference_top2_outputs_per_actual_charged_hour"])
    goal_rate = float(prereg["goal_scale_25_percent_threshold_outputs_per_charged_hour"])
    deadline = {
        "treatment": deadline_audit(RUN_ID),
        "source": deadline_audit(SOURCE_ID),
    }
    result = {
        "schema": "opencode-c15-multi-only-preserve-current-result-v1",
        "status": "terminal_host_scored_exposed_all_multi_test_screen",
        "generated_unix": time.time(),
        "treatment": treatment,
        "source_selected_predecessor": source,
        "common_retained_tasks": common,
        "aggregate": {
            "treatment_denominator_outputs": 63,
            "source_denominator_outputs": 43,
            "treatment_top2_outputs_per_charged_hour": treatment_rate,
            "source_top2_outputs_per_charged_hour": source_rate,
            "descriptive_rate_ratio": rate_ratio,
            "record_reference_top2_outputs_per_charged_hour": record_rate,
            "preregistered_goal_scale_threshold_outputs_per_charged_hour": goal_rate,
            "meets_preregistered_goal_scale_25_percent_rate": treatment_rate >= goal_rate,
            "meets_frozen_count_to_tie_record": treatment["top2_correct_outputs"] >= int(prereg["break_even_total_correct_outputs"]),
            "meets_frozen_count_to_exceed_record": treatment["top2_correct_outputs"] >= int(prereg["strictly_exceeds_record_total_correct_outputs"]),
            "meets_frozen_count_for_integer_25_percent_scale": treatment["top2_correct_outputs"] >= int(prereg["goal_scale_25_percent_threshold_correct_outputs"]),
        },
        "official_output_coverage": {
            "treatment": treatment_coverage,
            "source": source_coverage,
        },
        "score_time_curves": {
            "treatment": summarize_curve(ROOT, RUN_ID),
            "source": summarize_curve(ROOT, SOURCE_ID),
        },
        "deadline_audit": deadline,
        "query_labels_deployed": False,
        "historically_exposed": True,
        "independent_confirmation": False,
        "target_runtime_validated": False,
        "decision": (
            "promising_output_throughput_screen_requires_replication"
            if treatment_rate >= goal_rate
            else "does_not_meet_25_percent_descriptive_throughput_scale"
        ),
        "limits": [
            "The treatment replaces 18 tasks, so the overall rate ratio is descriptive rather than causal.",
            "The treatment and selected predecessor use different seeds and different panels.",
            "The 12 retained tasks provide a same-task, different-seed diagnostic only.",
            "Unfinished outputs remain zero in each panel's full output denominator.",
            "Physical four-L4 feasibility and independent confirmation remain absent.",
        ],
        "evidence": {
            "preparation_sha256": sha(PREP),
            "dispatch_sha256": sha(DISPATCH),
            "preregistration_sha256": sha(PREREG),
        },
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    OUT_MD.write_text(
        "# All-multi-test continuous-admission screen\n\n"
        f"- Treatment: **{treatment['top2_correct_outputs']}/63** correct top-2 outputs, "
        f"**{treatment_rate:.2f}/h**, {treatment['complete_tasks']}/30 tasks returned.\n"
        f"  Top-1: **{treatment['top1_correct_outputs']}/63**; fully solved tasks: "
        f"top-1 **{treatment['top1_fully_solved_tasks']}/30**, top-2 "
        f"**{treatment['top2_fully_solved_tasks']}/30**; returned output opportunities: "
        f"**{treatment_coverage['returned_outputs']}/63**.\n"
        f"- Selected mixed-panel predecessor (different seed): **{source['top2_correct_outputs']}/43**, "
        f"**{source_rate:.2f}/h**, {source['complete_tasks']}/30 tasks returned.\n"
        f"- Shared retained 12 tasks: treatment **{common['treatment_top2_correct_outputs']}"
        f"/{common['query_count']}**, source **{common['source_top2_correct_outputs']}"
        f"/{common['query_count']}**.\n"
        f"- Descriptive output-rate ratio: **{rate_ratio:.3f}x**.\n\n"
        "The overall panels differ on 18 tasks, so the rate ratio is a prospective throughput "
        "screen rather than a causal task-order estimate. Query labels stayed host-only.\n"
    )
    print(OUT)


if __name__ == "__main__":
    main()
