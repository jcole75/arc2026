#!/usr/bin/env python3
"""Verify the conditional GH200 no-ID 2048/4096 group-30 extension."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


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


def quality(score: dict[str, Any]) -> tuple[int, float]:
    return int(score["exact_task_count"]), float(score["macro_best_attempt_cell_accuracy"])


def verify_arm(root: Path, arm: str, steps: int, task_ids: list[str]) -> dict[str, Any]:
    arm_root = root / arm
    for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
        require((arm_root / name).is_file(), f"missing {arm}/{name}")
    result, submission, audit = (
        load(arm_root / name) for name in ("result.json", "submission.json", "prediction_audit.json")
    )
    require(result.get("task_ids") == task_ids, f"task drift: {arm}")
    require(result.get("prompt_enabled") is False and int(result.get("prompt_steps", -1)) == 0, f"ID leakage: {arm}")
    require(int(result.get("steps_per_group", -1)) == steps, f"step drift: {arm}")
    require(int(result.get("task_group_size", -1)) == 30, f"group drift: {arm}")
    require(int(result.get("decode_view_count", -1)) == 128, f"AIRV drift: {arm}")
    require(float(result.get("lora_learning_rate", -1)) == 0.002, f"LR drift: {arm}")
    require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
    require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"audit drift: {arm}")
    for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
        require(audit[key] == sha256(arm_root / name), f"frozen hash drift: {arm}/{name}")
    return {"result": result, "submission": submission}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upper-root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, upper = args.root.resolve(), args.upper_root.resolve()
    prereg_path, upper_verify_path = root / "preregistration.json", upper / "verification.json"
    for path in (prereg_path, root / "ADAPTIVE_COMPLETE", root / "FRONTIER_COMPLETE", upper / "VERIFY_COMPLETE", upper_verify_path):
        require(path.is_file(), f"missing required artifact: {path}")
    prereg, upper_verify = load(prereg_path), load(upper_verify_path)
    require(prereg.get("schema") == "nvarc-qwen2b-noid-group30-adaptive-gh200b-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed_during_prediction") is True, "label boundary drift")
    require(prereg.get("upper_verification_sha256") == sha256(upper_verify_path), "upper receipt drift")
    require(upper_verify.get("endpoint_extension_required") is True, "extension trigger drift")
    for key, receipt in prereg["inputs"].items():
        path = Path(receipt["path"])
        require(path.is_file() and sha256(path) == receipt["sha256"], f"input drift: {key}")
    task_ids = prereg["task_ids"]
    artifacts = {"no_id_lora2e3_s2048": verify_arm(root, "no_id_lora2e3_s2048", 2048, task_ids)}
    prefix = load(root / "schedule_s1024_s2048.json")
    require(prefix.get("status") == "verified_exact_schedule_prefix", "1024/2048 schedule audit failed")
    require((int(prefix["short_steps"]), int(prefix["long_steps"])) == (1024, 2048), "1024/2048 schedule drift")
    decision = load(root / "decision_after_2048.json")
    require(decision.get("status") == "verified_development_decision", "decision status drift")
    require(
        decision.get("analysis_sha256") == sha256(root / "analysis_after_2048.json"),
        "2048 decision analysis hash drift",
    )
    run_4096 = bool(decision["extend"])
    if run_4096:
        artifacts["no_id_lora2e3_s4096"] = verify_arm(root, "no_id_lora2e3_s4096", 4096, task_ids)
        prefix = load(root / "schedule_s2048_s4096.json")
        require(prefix.get("status") == "verified_exact_schedule_prefix", "2048/4096 schedule audit failed")
        require((int(prefix["short_steps"]), int(prefix["long_steps"])) == (2048, 4096), "2048/4096 schedule drift")
    else:
        require(not (root / "no_id_lora2e3_s4096").exists(), "4096 ran despite stop decision")
    analysis_path = root / "analysis.json"
    analysis = load(analysis_path)
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    require({row["arm"] for row in analysis["records"]} == set(artifacts), "analysis arm drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solution hash drift")
    solutions = load(solutions_path)
    scores = {arm: score_submission(item["submission"], solutions, task_ids) for arm, item in artifacts.items()}
    require(scores == {row["arm"]: row["score"] for row in analysis["records"]}, "independent score mismatch")
    previous = upper_verify["scores"]["no_id_lora2e3_s1024"]
    require(decision.get("previous_score") == previous and decision.get("candidate_score") == scores["no_id_lora2e3_s2048"], "decision score drift")
    require(run_4096 == (quality(scores["no_id_lora2e3_s2048"]) > quality(previous)), "decision rule drift")
    endpoint = not run_4096 or quality(scores["no_id_lora2e3_s4096"]) <= quality(scores["no_id_lora2e3_s2048"])
    combined = {**upper_verify["scores"], **scores}
    selected = min(combined, key=lambda arm: (-quality(combined[arm])[0], -quality(combined[arm])[1], int(arm.rsplit("_s", 1)[1])))
    receipt = {
        "schema": "nvarc-qwen2b-noid-group30-adaptive-gh200b-verification-v1",
        "status": "verified",
        "endpoint_bracketed": endpoint,
        "ran_4096": run_4096,
        "selected_arm": selected,
        "scores": scores,
        "combined_scores": combined,
        "task_ids": task_ids,
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_only_after_each_candidate_was_frozen": True,
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
