#!/usr/bin/env python3
"""Verify the prompt-8 fresh-ID 160/192/256 endpoint bracket."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


ARMS = {f"factorized_lora2e3_plr3e2_ps8_s{steps}": steps for steps in (160, 192, 256)}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def key(row: dict[str, Any]) -> tuple[float, ...]:
    score = row["score"]
    return (-int(score["exact_task_count"]), -float(score["macro_best_attempt_cell_accuracy"]), float(row["ttt_seconds"]), int(row["steps"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    prereg_path = root / "preregistration.json"
    for path in (prereg_path, root / "FRONTIER_COMPLETE", root / "SCHEDULE_AUDITS_COMPLETE", root / "analysis.json"):
        require(path.is_file(), f"missing artifact: {path}")
    prereg = load(prereg_path)
    require(prereg.get("schema") == "nvarc-qwen2b-factorized-group30-adaptive-horizon-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require(prereg.get("candidate_steps") == [160, 192, 256], "candidate drift")
    refined_path = Path(prereg["refined_verification_path"])
    require(sha256(refined_path) == prereg["refined_verification_sha256"], "refined receipt drift")
    refined = load(refined_path)
    require(refined.get("status") == "verified" and refined.get("selected_arm", "").endswith("_s128"), "adaptive trigger drift")
    for key_name, receipt in prereg["inputs"].items():
        path = Path(receipt["path"])
        require(path.is_file() and sha256(path) == receipt["sha256"], f"input drift: {key_name}")
    for name, short, long in (("schedule_s128_s160.json",128,160),("schedule_s160_s192.json",160,192),("schedule_s192_s256.json",192,256)):
        receipt = load(root / name)
        require(receipt.get("status") == "verified_exact_schedule_prefix" and receipt.get("prompt_enabled") is True, f"schedule audit failed: {name}")
        require((int(receipt["short_steps"]), int(receipt["long_steps"])) == (short, long), f"schedule horizon drift: {name}")
    task_ids = prereg["task_ids"]
    analysis_path = root / "analysis.json"
    analysis = load(analysis_path)
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    rows = {row["arm"]: row for row in analysis["records"]}
    require(set(rows) == set(ARMS), "analysis arm drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solution hash drift")
    solutions = load(solutions_path)
    records = []
    for arm, steps in ARMS.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).is_file(), f"missing {arm}/{name}")
        result, submission, audit = (load(arm_root / name) for name in ("result.json", "submission.json", "prediction_audit.json"))
        require(result.get("task_ids") == task_ids and int(result.get("steps_per_group", -1)) == steps, f"scope drift: {arm}")
        require(result.get("prompt_enabled") is True and int(result.get("prompt_steps", -1)) == 8, f"ID stopping drift: {arm}")
        require(float(result.get("lora_learning_rate", -1)) == 0.002 and float(result.get("prompt_learning_rate", -1)) == 0.03, f"LR drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"audit drift: {arm}")
        for field, name in (("config_sha256","config.json"),("result_sha256","result.json"),("submission_sha256","submission.json")):
            require(audit[field] == sha256(arm_root / name), f"frozen hash drift: {arm}/{name}")
        score = score_submission(submission, solutions, task_ids)
        require(score == rows[arm]["score"], f"independent score mismatch: {arm}")
        records.append({"arm": arm, "steps": steps, "prompt_steps": 8, "score": score, "ttt_seconds": float(rows[arm]["ttt_seconds"])})
    baseline_arm = "factorized_lora2e3_plr3e2_ps8_s128"
    baseline = {
        "arm": baseline_arm,
        "steps": 128,
        "prompt_steps": 8,
        "score": refined["scores"][baseline_arm],
        "ttt_seconds": float(refined["ttt_seconds"][baseline_arm]),
    }
    selected = min([baseline, *records], key=key)
    endpoint_bracketed = int(selected["steps"]) < 256
    verification = {
        "schema": "nvarc-qwen2b-factorized-group30-adaptive-horizon-verification-v1",
        "status": "verified",
        "endpoint_bracketed": endpoint_bracketed,
        "selected_arm": selected["arm"],
        "scores": {row["arm"]: row["score"] for row in records},
        "ttt_seconds": {row["arm"]: row["ttt_seconds"] for row in records},
        "task_ids": task_ids,
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_all_extension_predictions_frozen": True,
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
