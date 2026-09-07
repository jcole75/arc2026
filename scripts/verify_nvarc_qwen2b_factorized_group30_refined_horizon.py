#!/usr/bin/env python3
"""Verify and select the factorized-ID group-30 64/80/96/128 horizon."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


NEW_ARMS = {f"factorized_lora2e3_plr3e2_ps8_s{s}": s for s in (80, 96, 128)}
BASELINE = "factorized_lora2e3_plr3e2_ps8_s64"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, parent = args.root.resolve(), args.parent.resolve()
    prereg = load(root / "preregistration.json")
    require(prereg.get("schema") == "nvarc-qwen2b-factorized-group30-refined-horizon-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require(prereg.get("candidate_steps") == [80, 96, 128], "candidate drift")
    require(prereg.get("baseline_arm") == BASELINE, "baseline drift")
    for marker in ("FRONTIER_COMPLETE", "SCHEDULE_AUDITS_COMPLETE"):
        require((root / marker).is_file(), f"missing {marker}")
    require(prereg.get("parent_verification_sha256") == sha256(parent / "verification.json"), "parent verification drift")
    require(prereg.get("parent_baseline_submission_sha256") == sha256(parent / BASELINE / "submission.json"), "baseline submission drift")

    repo = Path("/home/jcole75/arc2026")
    inputs = {"EVALUATOR":repo/"scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py","AUDITOR":repo/"scripts/audit_nvarc_qwen_prediction_only.py","SCHEDULE_AUDITOR":repo/"scripts/audit_nvarc_horizon_schedule_prefix.py","ANALYZER":repo/"scripts/analyze_nvarc_qwen2b_single_group_frontier.py","VERIFIER":Path(__file__).resolve(),"RUNNER":repo/"scripts/run_local_nvarc_qwen2b_factorized_group30_refined_horizon.sh"}
    require(set(prereg.get("input_hashes", {})) == set(inputs), "input coverage drift")
    for key, path in inputs.items(): require(prereg["input_hashes"][key] == sha256(path), f"input drift: {key}")

    for name, short, long in (("schedule_s64_s80.json",64,80),("schedule_s80_s96.json",80,96),("schedule_s96_s128.json",96,128)):
        receipt = load(root / name)
        require(receipt.get("status") == "verified_exact_schedule_prefix" and receipt.get("prompt_enabled") is True, f"schedule audit failed: {name}")
        require((receipt.get("short_steps"), receipt.get("long_steps")) == (short, long), f"schedule steps drift: {name}")

    analysis = load(root / "analysis.json")
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    rows = {row["arm"]: row for row in analysis["records"]}
    require(set(rows) == set(NEW_ARMS), "new arm coverage drift")
    task_ids = prereg["task_ids"]
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solutions hash drift")
    solutions = load(solutions_path)
    scores = {}
    timings = {}
    for arm, steps in NEW_ARMS.items():
        arm_root = root / arm
        for name in ("COMPLETE","config.json","result.json","submission.json","prediction_audit.json"): require((arm_root/name).is_file(),f"missing {arm}/{name}")
        result, submission, audit = (load(arm_root/name) for name in ("result.json","submission.json","prediction_audit.json"))
        require(result.get("task_ids") == task_ids and result.get("steps_per_group") == steps, f"scope drift: {arm}")
        require(result.get("prompt_enabled") is True and result.get("prompt_steps") == 8, f"ID recipe drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"audit drift: {arm}")
        score = score_submission(submission, solutions, task_ids)
        require(score == rows[arm]["score"], f"score mismatch: {arm}")
        scores[arm] = score; timings[arm] = rows[arm]["ttt_seconds"]
    parent_receipt = load(parent / "verification.json")
    baseline = parent_receipt["factorized_control"]
    require(baseline["arm"] == BASELINE, "parent baseline identity drift")
    scores[BASELINE] = baseline["score"]; timings[BASELINE] = baseline["ttt_seconds"]
    horizons = {BASELINE:64, **NEW_ARMS}
    selected = min(horizons, key=lambda arm:(-scores[arm]["exact_task_count"],-scores[arm]["macro_best_attempt_cell_accuracy"],timings[arm],horizons[arm]))
    receipt={"schema":"nvarc-qwen2b-factorized-group30-refined-horizon-verification-v1","status":"verified","selected_arm":selected,"scores":scores,"ttt_seconds":timings,"task_ids":task_ids,"solutions_sha256":sha256(solutions_path),"solutions_opened_after_new_predictions_frozen":True,"preregistration_sha256":sha256(root/"preregistration.json"),"analysis_sha256":sha256(root/"analysis.json")}
    temporary=args.output.with_suffix('.json.tmp'); temporary.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n'); os.replace(temporary,args.output); print(json.dumps(receipt,indent=2,sort_keys=True)); return 0


if __name__ == "__main__": raise SystemExit(main())
