#!/usr/bin/env python3
"""Verify the preregistered adaptive 2048/4096 grouped-ID horizon extension."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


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


def quality(score: dict[str, Any]) -> tuple[int, float]:
    return int(score["exact_task_count"]), float(score["macro_best_attempt_cell_accuracy"])


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_arm(root: Path, arm: str, steps: int, task_ids: list[str]) -> dict[str, Any]:
    arm_root = root / arm
    for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
        require((arm_root / name).is_file(), f"missing {arm}/{name}")
    require(not (arm_root / "FAILED").exists(), f"failed arm: {arm}")
    config, result, audit = (load(arm_root / name) for name in ("config.json", "result.json", "prediction_audit.json"))
    require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
    require(config.get("task_ids") == task_ids == result.get("task_ids"), f"task drift: {arm}")
    require(result.get("mode") == "factorized" and result.get("prompt_enabled") is True, f"mode drift: {arm}")
    require(int(result.get("steps_per_group", -1)) == steps, f"step drift: {arm}")
    require(int(result.get("prompt_steps", -1)) == 128, f"prompt-step drift: {arm}")
    require(int(result.get("task_group_size", -1)) == 30, f"group-size drift: {arm}")
    require(int(result.get("decode_view_count", -1)) == 128, f"decode-view drift: {arm}")
    require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"audit failed: {arm}")
    for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
        require(audit.get(key) == sha256(arm_root / name), f"{key} drift: {arm}")
    return {"result": result, "submission": load(arm_root / "submission.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upper-root", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, upper = args.root.resolve(), args.upper_root.resolve()
    for path in (root / "frontier_config.json", root / "ADAPTIVE_COMPLETE", upper / "VERIFY_COMPLETE", upper / "horizon_selection.json"):
        require(path.is_file(), f"required artifact missing: {path}")
    prereg, selection, upper_verification = load(root / "frontier_config.json"), load(upper / "horizon_selection.json"), load(upper / "verification.json")
    require(prereg.get("schema") == "nvarc-qwen2b-factorized-horizon-group30-adaptive-extension-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require(prereg.get("policy_sha256") == sha256(args.policy.resolve()), "adaptive policy hash drift")
    require(prereg.get("upper_selection_sha256") == sha256(upper / "horizon_selection.json"), "upper selection hash drift")
    require(selection.get("endpoint_extension_required") is True, "adaptive extension was not triggered")
    require(selection.get("status") == "needs_extension", "selection status drift")
    require(prereg.get("upper_verification_sha256") == sha256(upper / "verification.json"), "upper verification hash drift")
    repo = Path("/home/jcole75/arc2026")
    code_inputs = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "auditor_sha256": repo / "scripts/audit_nvarc_qwen_prediction_only.py",
        "prefix_auditor_sha256": repo / "scripts/audit_nvarc_horizon_schedule_prefix.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
    }
    for key, path in code_inputs.items():
        require(prereg.get(key) == sha256(path), f"frozen code hash mismatch: {key}")
    challenges = repo / "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
    require(prereg.get("challenge_sha256") == sha256(challenges), "challenge hash drift")
    model = Path("/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16")
    require(prereg.get("model_config_sha256") == sha256(model / "config.json"), "model config hash drift")
    task_ids = selection["task_ids"]
    s2048 = "factorized_lora2e3_plr3e2_ps128_s2048"
    artifacts = {s2048: verify_arm(root, s2048, 2048, task_ids)}
    prefix1024 = load(root / "factorized_horizon_prefix_s1024_s2048.json")
    require(prefix1024.get("status") == "verified_exact_schedule_prefix", "1024/2048 prefix audit failed")
    require(prefix1024.get("prompt_enabled") is True, "1024/2048 prompt mode drift")
    require((prefix1024.get("short_steps"), prefix1024.get("long_steps")) == (1024, 2048), "1024/2048 prefix horizons drift")
    decision2048 = load(root / "decision_after_2048.json")
    require(decision2048.get("status") == "verified_adaptive_decision", "2048 decision missing")
    require(decision2048.get("previous_steps") == 1024 and decision2048.get("candidate_steps") == 2048, "2048 decision horizon drift")
    analysis2048_path = root / "analysis_after_2048.json"
    require(decision2048.get("analysis_sha256") == sha256(analysis2048_path), "2048 analysis hash drift")
    analysis2048 = load(analysis2048_path)
    require([row["arm"] for row in analysis2048["records"]] == [s2048], "2048 analysis arm drift")
    upper_score = upper_verification["scores"]["factorized_lora2e3_plr3e2_ps128_s1024"]
    score2048 = analysis2048["records"][0]["score"]
    require(decision2048.get("previous_score") == upper_score and decision2048.get("candidate_score") == score2048, "2048 decision score drift")
    extend4096 = quality(score2048) > quality(upper_score)
    require(decision2048.get("extend") is extend4096, "2048 decision rule drift")

    expected_arms = {s2048}
    if extend4096:
        s4096 = "factorized_lora2e3_plr3e2_ps128_s4096"
        expected_arms.add(s4096)
        artifacts[s4096] = verify_arm(root, s4096, 4096, task_ids)
        require((root / "factorized_horizon_prefix_s2048_s4096.json").is_file(), "4096 prefix audit missing")
        prefix4096 = load(root / "factorized_horizon_prefix_s2048_s4096.json")
        require(prefix4096.get("status") == "verified_exact_schedule_prefix", "2048/4096 prefix audit failed")
        require(prefix4096.get("prompt_enabled") is True, "2048/4096 prompt mode drift")
        require((prefix4096.get("short_steps"), prefix4096.get("long_steps")) == (2048, 4096), "2048/4096 prefix horizons drift")
    else:
        require(not (root / "factorized_lora2e3_plr3e2_ps128_s4096").exists(), "4096 arm exists despite stop decision")

    final_analysis_path = root / "analysis.json"
    final_analysis = load(final_analysis_path)
    require({row["arm"] for row in final_analysis["records"]} == expected_arms, "final analysis arm coverage drift")
    solutions_path = args.solutions.resolve()
    require(final_analysis.get("solutions_sha256") == sha256(solutions_path), "solutions hash drift")
    solutions = load(solutions_path)
    scores = {}
    for arm, item in artifacts.items():
        scores[arm] = score_submission(item["submission"], solutions, task_ids)
    analyzed = {row["arm"]: row["score"] for row in final_analysis["records"]}
    require(scores == analyzed, "independent score mismatch")
    verification = {
        "schema": "nvarc-qwen2b-factorized-horizon-group30-adaptive-extension-verification-v1",
        "status": "verified",
        "task_ids": task_ids,
        "ran_4096": extend4096,
        "scores": scores,
        "previous_1024_score": upper_score,
        "endpoint_bracketed": (not extend4096) or quality(scores[s4096]) <= quality(score2048),
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_only_after_each_candidate_was_frozen": True,
        "preregistration_sha256": sha256(root / "frontier_config.json"),
        "decision_after_2048_sha256": sha256(root / "decision_after_2048.json"),
        "analysis_after_2048_sha256": sha256(analysis2048_path),
        "final_analysis_sha256": sha256(final_analysis_path),
        "arm_hashes": {arm: {name.removesuffix(".json") + "_sha256": sha256(root / arm / name) for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")} for arm in expected_arms},
    }
    atomic_json(args.output.resolve(), verification)
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
