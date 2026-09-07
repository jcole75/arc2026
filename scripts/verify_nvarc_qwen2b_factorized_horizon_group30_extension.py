#!/usr/bin/env python3
"""Independently verify the scored 32/48-step factorized-ID extension."""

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
    prereg_path = root / "frontier_config.json"
    analysis_path = root / "analysis.json"
    for path in (
        prereg_path,
        analysis_path,
        root / "FRONTIER_COMPLETE",
        root / "PREFIX_AUDITS_COMPLETE",
        parent / "VERIFY_COMPLETE",
    ):
        require(path.exists(), f"required artifact missing: {path}")
    prereg = load(prereg_path)
    require(
        prereg.get("schema") == "nvarc-qwen2b-factorized-horizon-group30-extension-v1",
        "preregistration schema drift",
    )
    require(prereg.get("solutions_not_opened_or_hashed") is True, "preregistration label boundary drift")
    task_ids = prereg["task_ids"]
    expected_recipes = {
        "factorized_lora2e3_plr3e2_ps8_s32": 32,
        "factorized_lora2e3_plr3e2_ps8_s48": 48,
    }
    require(
        {name: int(recipe["steps"]) for name, recipe in prereg["recipes"].items()} == expected_recipes,
        "recipe drift",
    )
    repo = Path("/home/jcole75/arc2026")
    code_inputs = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "auditor_sha256": repo / "scripts/audit_nvarc_qwen_prediction_only.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
    }
    for key, path in code_inputs.items():
        require(prereg.get(key) == sha256(path), f"frozen code hash mismatch: {key}")
    challenge_path = Path(prereg["fixed"].get("challenges", prereg.get("challenges", "")))
    if not challenge_path.is_file():
        challenge_path = repo / "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
    require(prereg["challenge_sha256"] == sha256(challenge_path), "challenge hash mismatch")
    model = Path(
        "/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16"
    )
    require(prereg["model_config_sha256"] == sha256(model / "config.json"), "model config hash mismatch")
    parent_prereg = load(parent / "frontier_config.json")
    require(parent_prereg.get("model") == str(model), "parent model path mismatch")
    require(
        parent_prereg.get("model_weights_sha256") == sha256(model / "model.safetensors"),
        "model weights hash mismatch",
    )
    require(
        prereg["parent_verification_sha256"] == sha256(parent / "verification.json"),
        "parent verification hash mismatch",
    )
    require(
        prereg["parent_factorized_submission_sha256"]
        == sha256(parent / "factorized_lora2e3_plr3e2_ps8_s64/submission.json"),
        "parent submission hash mismatch",
    )

    frozen = {}
    for arm, steps in expected_recipes.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).exists(), f"missing {arm}/{name}")
        require(not (arm_root / "FAILED").exists(), f"failed arm: {arm}")
        config, result, submission, audit = (
            load(arm_root / name) for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")
        )
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(config.get("task_ids") == task_ids == result.get("task_ids"), f"task drift: {arm}")
        require(result.get("mode") == "factorized" and result.get("prompt_enabled") is True, f"mode drift: {arm}")
        require(int(result.get("steps_per_group", -1)) == steps, f"step drift: {arm}")
        require(int(result.get("prompt_steps", -1)) == 8, f"prompt-step drift: {arm}")
        require(int(result.get("task_group_size", -1)) == 30, f"group-size drift: {arm}")
        require(int(result.get("decode_view_count", -1)) == 128, f"AIRV drift: {arm}")
        require(audit.get("status") == "verified_prediction_only", f"prediction audit failed: {arm}")
        for key, name in (
            ("config_sha256", "config.json"),
            ("result_sha256", "result.json"),
            ("submission_sha256", "submission.json"),
        ):
            require(audit.get(key) == sha256(arm_root / name), f"{key} drift: {arm}")
        frozen[arm] = {"result": result, "submission": submission, "audit": audit}

    prefix_hashes = {}
    for label, short, long in (("s32_s48", 32, 48), ("s48_s64", 48, 64), ("s32_s64", 32, 64)):
        path = root / f"factorized_horizon_prefix_{label}.json"
        receipt = load(path)
        require(
            receipt.get("status") == "verified_exact_factorized_id_horizon_extension",
            f"prefix audit failed: {label}",
        )
        require(receipt.get("score_state") is None, f"prefix audit scored: {label}")
        require(
            (int(receipt["short_steps"]), int(receipt["long_steps"])) == (short, long),
            f"prefix horizon drift: {label}",
        )
        prefix_hashes[label] = sha256(path)

    analysis = load(analysis_path)
    require(analysis.get("status") == "complete", "analysis incomplete")
    require(analysis.get("solutions_opened_after_frontier_complete") is True, "analysis label boundary drift")
    require(analysis.get("task_ids") == task_ids, "analysis task drift")
    analyzed = {record["arm"]: record for record in analysis["records"]}
    require(set(analyzed) == set(expected_recipes), "analysis arm coverage drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solutions hash drift")
    solutions = load(solutions_path)
    scores = {}
    for arm, artifacts in frozen.items():
        recomputed = score_submission(artifacts["submission"], solutions, task_ids)
        require(recomputed == analyzed[arm]["score"], f"independent score mismatch: {arm}")
        scores[arm] = recomputed

    selected = min(
        expected_recipes,
        key=lambda arm: (
            -scores[arm]["exact_task_count"],
            -scores[arm]["macro_best_attempt_cell_accuracy"],
            expected_recipes[arm],
            float(frozen[arm]["result"]["group_reports"][0]["ttt_seconds"]),
            arm,
        ),
    )
    verification = {
        "schema": "nvarc-qwen2b-factorized-horizon-group30-extension-verification-v1",
        "status": "verified",
        "task_ids": task_ids,
        "selected_arm": selected,
        "scores": scores,
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
        "prefix_audit_sha256": prefix_hashes,
        "arm_hashes": {
            arm: {
                name.removesuffix(".json") + "_sha256": sha256(root / arm / name)
                for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")
            }
            for arm in expected_recipes
        },
    }
    atomic_json(args.output.resolve(), verification)
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
