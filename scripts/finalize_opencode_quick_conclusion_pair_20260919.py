#!/usr/bin/env python3
"""Wait for and adjudicate the frozen quick-conclusion OpenCode pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "control": "opencode_rlm27_quickconclusion_control_n30_c15_1200_seed18_20260919_v1",
    "treatment": "opencode_rlm27_quickconclusion_treatment_n30_c15_1200_seed18_20260919_v1",
}
OUTPUT = ROOT / "docs/experiments/opencode_quick_conclusion_pair_result_20260919.json"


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
    official_top1 = sum(float(row.get("top1_hits") or 0) / int(row["query_count"])
                        for row in returned if int(row.get("query_count") or 0) > 0)
    official_top2 = sum(float(row.get("top2_hits") or 0) / int(row["query_count"])
                        for row in returned if int(row.get("query_count") or 0) > 0)
    record_rows = records.get("records") or []
    unique_tasks = {row.get("task_id") for row in record_rows if row.get("task_id")}
    training_valid = {row.get("task_id") for row in record_rows
                      if row.get("training_ok_final") is True}
    usage = [row.get("usage") or {} for row in record_rows]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in usage)
    completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in usage)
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
        "prompt_tokens_lower_bound": prompt_tokens,
        "completion_tokens_lower_bound": completion_tokens,
        "evidence_sha256": {
            "HOST_SCORE.json": digest(score_path),
            "BUDGET_RESULT.json": digest(budget_path),
            "records.json": digest(records_path),
        },
    }


def main() -> int:
    while True:
        if all((ROOT / "eval_out" / run_id / "TERMINAL").exists() and
               (ROOT / "eval_out" / run_id / "HOST_SCORE.json").exists() and
               (ROOT / "eval_out" / run_id / "BUDGET_RESULT.json").exists()
               for run_id in RUNS.values()):
            break
        time.sleep(15)
    arms = {role: summarize(run_id) for role, run_id in RUNS.items()}
    control = arms["control"]
    treatment = arms["treatment"]
    correct_delta = treatment["top2_correct_outputs"] - control["top2_correct_outputs"]
    returned_delta = treatment["returned_tasks"] - control["returned_tasks"]
    points_delta = treatment["official_top2_points"] - control["official_top2_points"]
    passes_gate = correct_delta >= 1 and returned_delta >= 0 and points_delta >= 0
    payload = {
        "schema": "opencode-quick-conclusion-pair-result-v1",
        "status": "complete",
        "arms": arms,
        "deltas_treatment_minus_control": {
            "top2_correct_outputs": correct_delta,
            "top2_correct_outputs_per_hour": (
                treatment["top2_correct_outputs_per_hour"] - control["top2_correct_outputs_per_hour"]
            ),
            "returned_tasks": returned_delta,
            "official_top2_points": points_delta,
        },
        "promotion_gate_passed": passes_gate,
        "decision": ("replicate_or_confirm_treatment_before_policy_use" if passes_gate else
                     "reject_this_quick_conclusion_wording"),
        "scope_limit": "Single exposed-panel matched pair; not independent confirmation.",
        "finished_unix": time.time(),
    }
    temporary = OUTPUT.with_suffix(OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(OUTPUT)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
