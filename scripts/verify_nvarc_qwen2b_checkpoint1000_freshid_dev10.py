#!/usr/bin/env python3
"""Independently verify the checkpoint-1000 fresh-ID development gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission

ARMS = (
    "original_step17800_no_id",
    "checkpoint1000_continued_no_id",
    "checkpoint1000_factorized_model_no_id",
    "checkpoint1000_factorized_model_fresh_projected_ids",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    prereg_path, analysis_path = root / "preregistration.json", root / "analysis.json"
    for path in (prereg_path, analysis_path, root / "FRONTIER_COMPLETE"):
        require(path.is_file(), f"missing artifact: {path}")
    prereg, analysis = load(prereg_path), load(analysis_path)
    require(prereg.get("schema") == "nvarc-qwen2b-checkpoint1000-freshid-dev10-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    require(tuple(prereg.get("arms", [])) == ARMS and len(prereg.get("task_ids", [])) == 10, "scope drift")
    fixed = prereg["fixed"]
    require(fixed == {"decode_batch_size":64,"decode_views":128,"lora_alpha":16,"lora_learning_rate":0.0006666666666666666,"lora_r":16,"max_new_tokens":256,"physical_batch_size":10,"prompt_learning_rate":0.01,"prompt_steps":128,"seed":42,"steps":256,"task_group_size":10,"training_views":4,"virtual_tokens":1}, "recipe drift")
    repo = Path("/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/repo")
    inputs = {
        "EVALUATOR": repo / "nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split_gh200_compat.py",
        "BASE_EVALUATOR": repo / "nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "DEPENDENCY": repo / "nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "PROJECTED_EVALUATOR": repo / "nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split_gh200_compat.py",
        "BASE_PROJECTED_EVALUATOR": repo / "nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split.py",
        "AUDITOR": repo / "audit_nvarc_qwen_prediction_only.py",
        "ANALYZER": repo / "analyze_nvarc_qwen2b_groupwise_frontier.py",
        "VERIFIER": Path(__file__).resolve(),
        "RUNNER": repo / "run_gh200b_nvarc_qwen2b_checkpoint1000_freshid_dev10.sh",
    }
    require(set(prereg["input_hashes"]) == set(inputs), "input coverage drift")
    for key, path in inputs.items():
        require(prereg["input_hashes"][key] == sha256(path), f"input hash drift: {key}")
    challenge = Path("/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903/eval_data/hard100_challenges.json")
    require(prereg["challenge_sha256"] == sha256(challenge), "challenge drift")
    frozen: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).is_file(), f"missing {arm}/{name}")
        require(not (arm_root / "FAILED").exists(), f"failed arm: {arm}")
        result, submission, audit = (load(arm_root / name) for name in ("result.json", "submission.json", "prediction_audit.json"))
        require(result.get("task_ids") == prereg["task_ids"], f"task drift: {arm}")
        require(int(result.get("steps_per_group", -1)) == 256 and int(result.get("task_group_size", -1)) == 10, f"TTT drift: {arm}")
        require(int(result.get("decode_view_count", -1)) == 128, f"AIRV drift: {arm}")
        projected = arm.endswith("fresh_projected_ids")
        require(result.get("prompt_enabled") is projected, f"prompt mode drift: {arm}")
        require(int(result.get("prompt_steps", -1)) == (128 if projected else 0), f"prompt steps drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        if projected:
            require(result.get("conditioning_reuse_contract", "").startswith("reuse frozen projection only"), "fresh-ID contract drift")
            require(result.get("conditioning_projection_trainable") is False, "projection trainability drift")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"prediction audit: {arm}")
        for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
            require(audit.get(key) == sha256(arm_root / name), f"hash drift: {arm}/{name}")
        frozen[arm] = {"result": result, "submission": submission}
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    rows = {row["arm"]: row for row in analysis["records"]}
    require(set(rows) == set(ARMS), "analysis coverage drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solutions drift")
    solutions = load(solutions_path)
    scores = {}
    for arm in ARMS:
        score = score_submission(frozen[arm]["submission"], solutions, prereg["task_ids"])
        require(score == rows[arm]["score"], f"score mismatch: {arm}")
        scores[arm] = score
    noid = scores["checkpoint1000_continued_no_id"]
    projected = scores["checkpoint1000_factorized_model_fresh_projected_ids"]
    exact_deficit = int(noid["exact_task_count"]) - int(projected["exact_task_count"])
    cell_deficit = float(noid["macro_best_attempt_cell_accuracy"]) - float(projected["macro_best_attempt_cell_accuracy"])
    severe = (exact_deficit >= 2 and cell_deficit >= 0.10) or cell_deficit >= 0.20
    selected = min(ARMS, key=lambda arm: (-scores[arm]["exact_task_count"], -scores[arm]["macro_best_attempt_cell_accuracy"], float(frozen[arm]["result"]["group_reports"][0]["ttt_seconds"]), arm))
    receipt = {
        "schema":"nvarc-qwen2b-checkpoint1000-freshid-dev10-verification-v1",
        "status":"verified",
        "selected_arm":selected,
        "scores":scores,
        "factorized_vs_continued_noid":{"exact_deficit":exact_deficit,"macro_cell_deficit":cell_deficit,"severe_regression_stop_signal":severe},
        "solutions_opened_after_predictions_frozen":True,
        "solutions_sha256":sha256(solutions_path),
        "preregistration_sha256":sha256(prereg_path),
        "analysis_sha256":sha256(analysis_path),
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
