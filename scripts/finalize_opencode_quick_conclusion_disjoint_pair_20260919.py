#!/usr/bin/env python3
"""Wait for and adjudicate the task-disjoint quick-conclusion pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "treatment": "opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1",
    "control": "opencode_rlm27_quickconclusion_disjointcontrol_n30_c15_1200_seed31_20260919_v1",
}
OUTPUT = ROOT / "docs/experiments/opencode_quick_conclusion_disjoint_pair_result_20260919.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(run_id: str) -> dict:
    run = ROOT / "eval_out" / run_id
    score_path = run / "HOST_SCORE.json"
    budget_path = run / "BUDGET_RESULT.json"
    records_path = run / "text/pilot/records.json"
    score = read(score_path)
    budget = read(budget_path)
    records = read(records_path)
    rows = score.get("task_rows") or []
    charged = float(budget["actual_elapsed_seconds"])
    returned = [row for row in rows if row.get("complete")]
    official_top1 = sum(
        float(row.get("top1_hits") or 0) / int(row["query_count"])
        for row in returned if int(row.get("query_count") or 0) > 0
    )
    official_top2 = sum(
        float(row.get("top2_hits") or 0) / int(row["query_count"])
        for row in returned if int(row.get("query_count") or 0) > 0
    )
    record_rows = records.get("records") or []
    unique_tasks = {row.get("task_id") for row in record_rows if row.get("task_id")}
    training_valid = {
        row.get("task_id") for row in record_rows if row.get("training_ok_final") is True
    }
    return {
        "run_id": run_id,
        "charged_seconds": charged,
        "returned_tasks": len(returned),
        "record_task_count": len(unique_tasks),
        "training_verified_tasks": len(training_valid),
        "top1_correct_outputs": int(score.get("top1_hits") or 0),
        "top2_correct_outputs": int(score.get("top2_hits") or 0),
        "top2_correct_outputs_per_hour": float(score.get("top2_hits") or 0) * 3600 / charged,
        "official_top1_points": official_top1,
        "official_top2_points": official_top2,
        "evidence_sha256": {
            "HOST_SCORE.json": digest(score_path),
            "BUDGET_RESULT.json": digest(budget_path),
            "records.json": digest(records_path),
        },
    }


def main() -> int:
    while True:
        if all(
            (ROOT / "eval_out" / run_id / "TERMINAL").exists()
            and (ROOT / "eval_out" / run_id / "HOST_SCORE.json").exists()
            and (ROOT / "eval_out" / run_id / "BUDGET_RESULT.json").exists()
            for run_id in RUNS.values()
        ):
            break
        time.sleep(15)
    arms = {role: summarize(run_id) for role, run_id in RUNS.items()}
    treatment = arms["treatment"]
    control = arms["control"]
    correct_delta = treatment["top2_correct_outputs"] - control["top2_correct_outputs"]
    rate_delta = treatment["top2_correct_outputs_per_hour"] - control["top2_correct_outputs_per_hour"]
    returned_delta = treatment["returned_tasks"] - control["returned_tasks"]
    points_delta = treatment["official_top2_points"] - control["official_top2_points"]
    treatment_absolute_gate = (
        treatment["returned_tasks"] >= 2
        and treatment["top2_correct_outputs"] >= 2
        and treatment["official_top2_points"] >= 1.0
        and treatment["top2_correct_outputs_per_hour"] > 2.99
    )
    matched_gain_gate = correct_delta >= 1 and rate_delta > 0 and returned_delta >= 0 and points_delta >= 0
    payload = {
        "schema": "opencode-quick-conclusion-disjoint-pair-result-v1",
        "status": "complete",
        "arms": arms,
        "deltas_treatment_minus_control": {
            "top2_correct_outputs": correct_delta,
            "top2_correct_outputs_per_hour": rate_delta,
            "returned_tasks": returned_delta,
            "official_top2_points": points_delta,
        },
        "treatment_absolute_gate_passed": treatment_absolute_gate,
        "matched_prompt_gain_gate_passed": matched_gain_gate,
        "task_disjoint_replication_passed": treatment_absolute_gate and matched_gain_gate,
        "decision": (
            "promote_quick_conclusion_prompt_to_competition_policy_candidate"
            if treatment_absolute_gate and matched_gain_gate
            else "do_not_promote_quick_conclusion_prompt"
        ),
        "scope": "Matched reverse-order pair on a frozen 30-task/43-output public-evaluation panel disjoint from the exposed discovery panel.",
        "finished_unix": time.time(),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
