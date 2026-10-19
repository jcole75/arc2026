#!/usr/bin/env python3
"""Seal the recovered seed-20 verifier-receipt replication and pooled decision."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from report_opencode_rescue_pair_20260915 import read, sha, summarize


ROOT = Path(__file__).resolve().parents[1]
TREATMENT = (
    "opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_"
    "treatment_replication_seed20260920_20260915_v1"
)
CONTROL = (
    "opencode_rlm27_ctx65k_n30_c15_first_candidate_receipt_"
    "control_replication_seed20260920_20260915_v1"
)
SOURCE_RESULT = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_pair_v6_result_20260915.json"
PREREG = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_replication_seed20_preregistration_20260915.json"
OUT = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_replication_seed20_result_20260919.json"
NOTE = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_replication_seed20_result_20260919.md"


def task_deltas(control: dict, treatment: dict) -> list[dict]:
    rows = []
    for task_id in sorted(control["task_rows"]):
        left = control["task_rows"][task_id]
        right = treatment["task_rows"][task_id]
        if left["query_count"] != right["query_count"]:
            raise RuntimeError(f"{task_id}: query denominator mismatch")
        delta = int(right.get("top2_hits") or 0) - int(left.get("top2_hits") or 0)
        if delta:
            rows.append({
                "task_id": task_id,
                "query_count": int(left["query_count"]),
                "treatment_minus_control_top2_correct_outputs": delta,
            })
    return rows


def main() -> None:
    if OUT.exists() or NOTE.exists():
        raise FileExistsError(OUT if OUT.exists() else NOTE)
    prereg = read(PREREG)
    source = read(SOURCE_RESULT)
    if prereg.get("objective_falsifier") != (
        "treatment correct outputs per deployment-equivalent hour minus control <= 0 on seed 20260920"
    ):
        raise RuntimeError("preregistered falsifier changed")
    if source.get("conditional_replication_gate_passed") is not True:
        raise RuntimeError("source pair did not authorize the replication")

    treatment = summarize(TREATMENT, expected_query_count=49)
    control = summarize(CONTROL, expected_query_count=49)
    if treatment["panel_sha256"] != control["panel_sha256"]:
        raise RuntimeError("replication panels differ")
    if treatment["panel_sha256"] != source["treatment"]["panel_sha256"]:
        raise RuntimeError("replication panel differs from source pair")

    treatment["deployment_equivalent_seconds"] = 3600.0
    control["deployment_equivalent_seconds"] = 3600.0
    delta_outputs = treatment["top2_correct_outputs"] - control["top2_correct_outputs"]
    delta_rate = (
        treatment["top2_correct_outputs_per_charged_hour"]
        - control["top2_correct_outputs_per_charged_hour"]
    )
    contributions = task_deltas(control, treatment)
    largest = max((abs(row["treatment_minus_control_top2_correct_outputs"])
                   for row in contributions), default=0)

    source_delta = int(source["delta"]["top2_correct_outputs"])
    pooled_treatment = (
        int(source["treatment"]["top2_correct_outputs"])
        + treatment["top2_correct_outputs"]
    )
    pooled_control = (
        int(source["control"]["top2_correct_outputs"])
        + control["top2_correct_outputs"]
    )
    replicated_success = bool(
        source_delta > 0
        and delta_outputs > 0
        and pooled_treatment > pooled_control
        and pooled_treatment - pooled_control - max(
            int(source.get("largest_absolute_task_output_contribution") or 0), largest
        ) > 0
    )
    result = {
        "schema": "opencode-c15-first-candidate-receipt-seed20-result-v1",
        "status": "terminal_host_scored_recovered_replication",
        "generated_unix": time.time(),
        "treatment": treatment,
        "control": control,
        "delta_treatment_minus_control": {
            "top1_correct_outputs": (
                treatment["top1_correct_outputs"] - control["top1_correct_outputs"]
            ),
            "top2_correct_outputs": delta_outputs,
            "official_top2_points": (
                treatment["official_top2_points"] - control["official_top2_points"]
            ),
            "complete_tasks": treatment["complete_tasks"] - control["complete_tasks"],
            "charged_seconds": treatment["charged_seconds"] - control["charged_seconds"],
            "top2_correct_outputs_per_charged_hour": delta_rate,
            "deployment_equivalent_top2_outputs_per_hour": delta_outputs,
        },
        "task_contributions": contributions,
        "largest_absolute_task_output_contribution": largest,
        "objective_falsifier_triggered": delta_outputs <= 0,
        "replicated_success_rule_passed": replicated_success,
        "pooled_two_seed": {
            "treatment_top2_correct_outputs": pooled_treatment,
            "control_top2_correct_outputs": pooled_control,
            "delta": pooled_treatment - pooled_control,
            "interpretation": (
                "Pooled gain comes entirely from seed 19; seed 20 did not replicate it."
            ),
        },
        "decision": "reject_promotion_no_third_receipt_run",
        "query_labels_deployed": False,
        "promotion_authorized": False,
        "evidence": {
            "preregistration_sha256": sha(PREREG),
            "source_result_sha256": sha(SOURCE_RESULT),
            "treatment_records_sha256": hashlib.sha256(
                (ROOT / "eval_out" / TREATMENT / "text/pilot/records.json").read_bytes()
            ).hexdigest(),
            "control_records_sha256": hashlib.sha256(
                (ROOT / "eval_out" / CONTROL / "text/pilot/records.json").read_bytes()
            ).hexdigest(),
        },
        "limits": [
            "Both paired seeds use the same exposed development panel.",
            "Token receipts are incomplete and are retained as lower bounds.",
            "Host labels were applied only after both terminal prediction artifacts were frozen.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    NOTE.write_text(
        "# Candidate-bound verifier receipt: recovered seed-20 replication\n\n"
        f"- Treatment: **{treatment['top2_correct_outputs']}/49** top-2 outputs, "
        f"{treatment['complete_tasks']}/30 tasks returned in "
        f"{treatment['charged_seconds']:.1f}s.\n"
        f"- Control: **{control['top2_correct_outputs']}/49** top-2 outputs, "
        f"{control['complete_tasks']}/30 tasks returned in "
        f"{control['charged_seconds']:.1f}s.\n"
        f"- Treatment minus control: **{delta_outputs:+d} correct outputs**, "
        f"{delta_rate:+.4f} correct outputs/hour, and "
        f"{treatment['complete_tasks'] - control['complete_tasks']:+d} returned tasks.\n"
        f"- Two-seed pooled outputs: treatment **{pooled_treatment}**, control "
        f"**{pooled_control}**; the pooled gain comes entirely from seed 19.\n"
        "- The preregistered seed-20 falsifier fired. The treatment is not promoted, "
        "and a third receipt run is not justified.\n\n"
        "This result was recovered from the already frozen terminal artifacts. Query "
        "labels were applied only by the separate host scorer.\n"
    )
    print(OUT)


if __name__ == "__main__":
    main()
