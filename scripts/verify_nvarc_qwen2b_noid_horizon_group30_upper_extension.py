#!/usr/bin/env python3
"""Independently verify the no-ID 256/512/1024 grouped-TTT frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission

EXPECTED = {f"no_id_lora2e3_s{step}": step for step in (256, 512, 1024)}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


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
    prereg_path, analysis_path = root / "frontier_config.json", root / "analysis.json"
    for path in (prereg_path, analysis_path, root / "FRONTIER_COMPLETE", root / "PREFIX_AUDITS_COMPLETE", parent / "VERIFY_COMPLETE"):
        require(path.is_file(), f"required artifact missing: {path}")
    prereg = load(prereg_path)
    require(prereg.get("schema") == "nvarc-qwen2b-noid-horizon-group30-upper-extension-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require({arm: int(recipe["steps"]) for arm, recipe in prereg["recipes"].items()} == EXPECTED, "recipe drift")
    repo = Path("/home/jcole75/arc2026")
    inputs = {
        "EVALUATOR": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "AUDITOR": repo / "scripts/audit_nvarc_qwen_prediction_only.py",
        "PREFIX_AUDITOR": repo / "scripts/audit_nvarc_horizon_schedule_prefix.py",
        "ANALYZER": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "VERIFIER": Path(__file__).resolve(),
    }
    require(set(prereg["input_hashes"]) == set(inputs), "input hash coverage drift")
    for key, path in inputs.items():
        require(prereg["input_hashes"][key] == sha256(path), f"code hash drift: {key}")
    challenges = repo / "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
    require(prereg["challenge_sha256"] == sha256(challenges), "challenge hash drift")
    require(prereg["parent_verification_sha256"] == sha256(parent / "verification.json"), "parent verification drift")
    require(prereg["parent_noid_submission_sha256"] == sha256(parent / "no_id_lora2e3_s128/submission.json"), "parent no-ID hash drift")
    task_ids = prereg["task_ids"]
    frozen: dict[str, dict[str, Any]] = {}
    for arm, steps in EXPECTED.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).is_file(), f"missing {arm}/{name}")
        require(not (arm_root / "FAILED").exists(), f"failed arm: {arm}")
        config, result, submission, audit = (load(arm_root / name) for name in ("config.json", "result.json", "submission.json", "prediction_audit.json"))
        require(config.get("task_ids") == result.get("task_ids") == task_ids, f"task drift: {arm}")
        require(result.get("prompt_enabled") is False and int(result.get("prompt_steps", -1)) == 0, f"ID leakage: {arm}")
        require(int(result.get("steps_per_group", -1)) == steps, f"step drift: {arm}")
        require(float(result.get("lora_learning_rate", -1)) == 0.002, f"LR drift: {arm}")
        require(int(result.get("task_group_size", -1)) == 30 and int(result.get("decode_view_count", -1)) == 128, f"batch/decode drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"prediction audit: {arm}")
        for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
            require(audit[key] == sha256(arm_root / name), f"artifact hash drift: {arm}/{name}")
        frozen[arm] = {"result": result, "submission": submission}
    for label, short, long in (("s128_s256", 128, 256), ("s256_s512", 256, 512), ("s512_s1024", 512, 1024)):
        receipt = load(root / f"noid_horizon_prefix_{label}.json")
        require(receipt.get("status") == "verified_exact_schedule_prefix", f"prefix audit: {label}")
        require(receipt.get("prompt_enabled") is False, f"prefix prompt mode: {label}")
        require(int(receipt.get("exact_schedule_prefix_length", -1)) == short, f"prefix length: {label}")
        require((int(receipt["short_steps"]), int(receipt["long_steps"])) == (short, long), f"prefix steps: {label}")
        require(receipt.get("score_state") is None, f"prefix scored: {label}")
    analysis = load(analysis_path)
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    analyzed = {row["arm"]: row for row in analysis["records"]}
    require(set(analyzed) == set(EXPECTED), "analysis arms drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solution hash drift")
    solutions = load(solutions_path)
    scores = {}
    for arm, artifacts in frozen.items():
        score = score_submission(artifacts["submission"], solutions, task_ids)
        require(score == analyzed[arm]["score"], f"score drift: {arm}")
        scores[arm] = score
    selected = min(EXPECTED, key=lambda arm: (-scores[arm]["exact_task_count"], -scores[arm]["macro_best_attempt_cell_accuracy"], float(frozen[arm]["result"]["group_reports"][0]["ttt_seconds"]), EXPECTED[arm]))
    receipt = {
        "schema": "nvarc-qwen2b-noid-horizon-group30-upper-extension-verification-v1",
        "status": "verified",
        "selected_arm": selected,
        "scores": scores,
        "task_ids": task_ids,
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
        "endpoint_extension_required": (
            scores["no_id_lora2e3_s1024"]["exact_task_count"],
            scores["no_id_lora2e3_s1024"]["macro_best_attempt_cell_accuracy"],
        ) > (
            scores["no_id_lora2e3_s512"]["exact_task_count"],
            scores["no_id_lora2e3_s512"]["macro_best_attempt_cell_accuracy"],
        ),
    }
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
