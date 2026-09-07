#!/usr/bin/env python3
"""Verify the factorized upper frontier after the exact-schedule audit correction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


EXPECTED = {
    "factorized_lora2e3_plr3e2_ps128_s256": 256,
    "factorized_lora2e3_plr3e2_ps128_s512": 512,
    "factorized_lora2e3_plr3e2_ps128_s1024": 1024,
}
PREFIXES = (("s256_s512", 256, 512), ("s512_s1024", 512, 1024), ("s256_s1024", 256, 1024))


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
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, parent = args.root.resolve(), args.parent.resolve()
    repo = Path("/home/jcole75/arc2026")
    prereg_path = root / "frontier_config.json"
    analysis_path = root / "analysis.json"
    correction_path = root / "audit_correction.json"
    for path in (
        prereg_path,
        analysis_path,
        correction_path,
        root / "FRONTIER_COMPLETE",
        root / "SCHEDULE_PREFIX_AUDITS_COMPLETE",
        parent / "VERIFY_COMPLETE",
    ):
        require(path.is_file(), f"required artifact missing: {path}")

    prereg = load(prereg_path)
    require(prereg.get("schema") == "nvarc-qwen2b-factorized-horizon-group30-upper-extension-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require({name: int(recipe["steps"]) for name, recipe in prereg["recipes"].items()} == EXPECTED, "recipe drift")
    frozen_inputs = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "auditor_sha256": repo / "scripts/audit_nvarc_qwen_prediction_only.py",
        "prefix_auditor_sha256": repo / "scripts/audit_nvarc_factorized_horizon_prefix.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": repo / "scripts/verify_nvarc_qwen2b_factorized_horizon_group30_upper_extension.py",
    }
    for key, path in frozen_inputs.items():
        require(prereg.get(key) == sha256(path), f"original preregistered hash drift: {key}")

    correction = load(correction_path)
    require(correction.get("schema") == "nvarc-horizon-audit-correction-v1", "correction schema drift")
    require(correction.get("status") == "documented_exact-loss-prefix-rejection", "correction status drift")
    require(int(correction.get("old_auditor_exit_code", 0)) != 0, "old auditor unexpectedly passed")
    require(correction.get("prediction_artifacts_unchanged") is True, "prediction mutation declared")
    correction_inputs = {
        "old_auditor_sha256": repo / "scripts/audit_nvarc_factorized_horizon_prefix.py",
        "schedule_auditor_sha256": repo / "scripts/audit_nvarc_horizon_schedule_prefix.py",
        "recovery_verifier_sha256": Path(__file__).resolve(),
        "recovery_runner_sha256": repo / "scripts/recover_nvarc_qwen2b_factorized_horizon_group30_upper_extension.sh",
    }
    for key, path in correction_inputs.items():
        require(correction.get(key) == sha256(path), f"correction code hash drift: {key}")
    failure_log = root / "exact_loss_prefix_failure.log"
    require(correction.get("old_failure_log_sha256") == sha256(failure_log), "failure log hash drift")
    require("loss prefix differs at full JSON precision" in failure_log.read_text(encoding="utf-8"), "unexpected old-audit failure")

    challenges = repo / "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
    require(prereg.get("challenge_sha256") == sha256(challenges), "challenge hash drift")
    require(prereg.get("parent_verification_sha256") == sha256(parent / "verification.json"), "parent verification drift")
    task_ids = prereg["task_ids"]
    frozen: dict[str, dict[str, Any]] = {}
    for arm, steps in EXPECTED.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).is_file(), f"missing {arm}/{name}")
        require(not (arm_root / "FAILED").exists(), f"failed prediction arm: {arm}")
        result, submission, audit = (load(arm_root / name) for name in ("result.json", "submission.json", "prediction_audit.json"))
        require(result.get("task_ids") == task_ids, f"task drift: {arm}")
        require(result.get("mode") == "factorized" and result.get("prompt_enabled") is True, f"mode drift: {arm}")
        require(int(result.get("steps_per_group", -1)) == steps and int(result.get("prompt_steps", -1)) == 128, f"horizon drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"prediction audit: {arm}")
        for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
            require(audit.get(key) == sha256(arm_root / name), f"artifact hash drift: {arm}/{name}")
        frozen[arm] = {"result": result, "submission": submission}

    prefix_hashes = {}
    for label, short, long in PREFIXES:
        path = root / f"factorized_schedule_prefix_{label}.json"
        receipt = load(path)
        require(receipt.get("status") == "verified_exact_schedule_prefix", f"schedule audit failed: {label}")
        require(receipt.get("prompt_enabled") is True and receipt.get("score_state") is None, f"schedule audit boundary drift: {label}")
        require((int(receipt["short_steps"]), int(receipt["long_steps"])) == (short, long), f"schedule horizon drift: {label}")
        require(int(receipt.get("exact_schedule_prefix_length", -1)) == short, f"schedule prefix length drift: {label}")
        prefix_hashes[label] = sha256(path)

    analysis = load(analysis_path)
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    analyzed = {row["arm"]: row for row in analysis["records"]}
    require(set(analyzed) == set(EXPECTED), "analysis arm coverage drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solutions hash drift")
    solutions = load(solutions_path)
    scores = {}
    for arm, artifacts in frozen.items():
        score = score_submission(artifacts["submission"], solutions, task_ids)
        require(score == analyzed[arm]["score"], f"score mismatch: {arm}")
        scores[arm] = score
    selected = min(EXPECTED, key=lambda arm: (-scores[arm]["exact_task_count"], -scores[arm]["macro_best_attempt_cell_accuracy"], EXPECTED[arm]))
    receipt = {
        "schema": "nvarc-qwen2b-factorized-horizon-group30-upper-extension-verification-v2",
        "status": "verified_with_exact_schedule_audit_correction",
        "selected_arm": selected,
        "scores": scores,
        "task_ids": task_ids,
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
        "audit_correction_sha256": sha256(correction_path),
        "schedule_prefix_audit_sha256": prefix_hashes,
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
