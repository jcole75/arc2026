#!/usr/bin/env python3
"""Verify the label-free s512 collapse stop and score the frozen s256/s512 arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


ARMS = {
    "factorized_lora2e3_plr3e2_ps128_s256": 256,
    "factorized_lora2e3_plr3e2_ps128_s512": 512,
}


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


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    decision_path = root / "early_stop_decision.json"
    analysis_path = root / "analysis.json"
    schedule_path = root / "factorized_schedule_prefix_s256_s512.json"
    for path in (
        root / "frontier_config.json",
        root / "EARLY_STOP_PREDICTIONS_FROZEN",
        decision_path,
        analysis_path,
        schedule_path,
    ):
        require(path.is_file(), f"missing artifact: {path}")

    decision = load(decision_path)
    require(decision.get("schema") == "nvarc-qwen2b-factorized-horizon-early-stop-v1", "decision schema drift")
    require(decision.get("decision_basis") == "prediction_validity_without_labels", "decision used labels")
    require(decision.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require(decision.get("s256_valid_decode_views") == 1883, "s256 validity drift")
    require(decision.get("s512_valid_decode_views") == 0, "s512 is not dominated")
    require(decision.get("s512_final_loss") == 2.790865659713745, "s512 terminal loss drift")
    prereg = load(root / "frontier_config.json")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "original preregistration label boundary drift")
    require(prereg.get("task_ids") == decision.get("task_ids"), "preregistered task drift")
    repo = Path("/home/jcole75/arc2026")
    inputs = {
        "AUDITOR": repo / "scripts/audit_nvarc_horizon_schedule_prefix.py",
        "ANALYZER": repo / "scripts/analyze_nvarc_qwen2b_single_group_frontier.py",
        "VERIFIER": Path(__file__).resolve(),
        "SELF": repo / "scripts/finalize_nvarc_qwen2b_factorized_horizon_early_stop_s512.sh",
    }
    require(set(decision.get("input_hashes", {})) == set(inputs), "decision input coverage drift")
    for key, path in inputs.items():
        require(decision["input_hashes"][key] == sha256(path), f"decision input drift: {key}")
    abort_path = root / "factorized_lora2e3_plr3e2_ps128_s1024" / "ABORTED_PREDICTION_VALIDITY_DOMINATED.txt"
    require(abort_path.is_file() and decision.get("s1024_abort_marker_sha256") == sha256(abort_path), "s1024 abort receipt drift")
    require(not (root / "factorized_lora2e3_plr3e2_ps128_s1024" / "COMPLETE").exists(), "s1024 unexpectedly completed")

    schedule = load(schedule_path)
    require(schedule.get("status") == "verified_exact_schedule_prefix", "schedule audit failed")
    require(schedule.get("prompt_enabled") is True, "ID schedule flag drift")
    require((schedule.get("short_steps"), schedule.get("long_steps")) == (256, 512), "schedule horizon drift")

    task_ids = decision["task_ids"]
    frozen: dict[str, dict[str, Any]] = {}
    for arm, steps in ARMS.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).is_file(), f"missing {arm}/{name}")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        audit = load(arm_root / "prediction_audit.json")
        require(result.get("task_ids") == task_ids and len(task_ids) == 30, f"task drift: {arm}")
        require(result.get("mode") == "factorized" and result.get("prompt_enabled") is True, f"mode drift: {arm}")
        require(result.get("steps_per_group") == steps and result.get("prompt_steps") == 128, f"horizon drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"audit drift: {arm}")
        for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
            require(audit.get(key) == sha256(arm_root / name), f"hash drift: {arm}/{name}")
        frozen[arm] = {"result": result, "submission": submission}

    analysis = load(analysis_path)
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    rows = {row["arm"]: row for row in analysis["records"]}
    require(set(rows) == set(ARMS), "analysis coverage drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solutions hash drift")
    solutions = load(solutions_path)
    scores = {}
    for arm in ARMS:
        score = score_submission(frozen[arm]["submission"], solutions, task_ids)
        require(score == rows[arm]["score"], f"score mismatch: {arm}")
        scores[arm] = score
    selected = min(ARMS, key=lambda arm: (-scores[arm]["exact_task_count"], -scores[arm]["macro_best_attempt_cell_accuracy"], ARMS[arm]))
    receipt = {
        "schema": "nvarc-qwen2b-factorized-horizon-early-stop-verification-v1",
        "status": "verified_prediction_validity_early_stop",
        "selected_arm": selected,
        "scores": scores,
        "task_ids": task_ids,
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_only_after_early_stop_predictions_frozen": True,
        "decision_sha256": sha256(decision_path),
        "analysis_sha256": sha256(analysis_path),
        "schedule_audit_sha256": sha256(schedule_path),
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
