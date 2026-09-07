#!/usr/bin/env python3
"""Verify and select ID stopping at a previously selected grouped LoRA horizon."""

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


def selection_key(record: dict[str, Any]) -> tuple[float, ...]:
    score = record["score"]
    return (-int(score["exact_task_count"]), -float(score["macro_best_attempt_cell_accuracy"]), float(record["ttt_seconds"]), int(record["prompt_steps"]))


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
    prereg_path, analysis_path = root / "frontier_config.json", root / "analysis.json"
    for path in (prereg_path, analysis_path, root / "FRONTIER_COMPLETE"):
        require(path.is_file(), f"required artifact missing: {path}")
    prereg, analysis = load(prereg_path), load(analysis_path)
    require(prereg.get("schema") == "nvarc-qwen2b-factorized-id-stop-selected-horizon-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    repo = Path("/home/jcole75/arc2026")
    code_inputs = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "auditor_sha256": repo / "scripts/audit_nvarc_qwen_prediction_only.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
    }
    for key, path in code_inputs.items():
        require(prereg.get(key) == sha256(path), f"frozen code hash mismatch: {key}")
    challenges = repo / "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
    require(prereg.get("challenge_sha256") == sha256(challenges), "challenge hash drift")
    model = Path("/media/jcole75/8T/1aaa-2026-arc-data/work/kaggle_models/nvarc-qwen3-2b-nemo-rebuilt-step17800-hf/transformers/step17800-bfloat16")
    require(prereg.get("model_config_sha256") == sha256(model / "config.json"), "model config hash drift")
    selection_path = Path(prereg["lora_selection_path"])
    require(selection_path.is_file() and prereg["lora_selection_sha256"] == sha256(selection_path), "LoRA selection drift")
    lora_selection = load(selection_path)
    require(lora_selection.get("status") == "verified" and lora_selection.get("endpoint_bracketed") is True, "LoRA horizon is not bracketed")
    steps, task_ids = int(lora_selection["selected_steps"]), lora_selection["task_ids"]
    candidates = [value for value in (8, 32, 64, 128, 256) if value <= steps]
    require(prereg.get("prompt_step_candidates") == candidates, "ID-stop candidates drift")
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    require(analysis.get("task_ids") == task_ids, "task panel drift")
    solutions_path = args.solutions.resolve()
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solutions hash drift")
    solutions = load(solutions_path)
    records = analysis["records"]
    require({int(row["prompt_steps"]) for row in records} == set(candidates), "analysis candidate coverage drift")
    require(all(int(row["steps_per_group"]) == steps for row in records), "LoRA horizon drift")
    analyzed = {row["arm"]: row for row in records}
    arm_hashes = {}
    for arm, row in analyzed.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json", "prediction_audit.json"):
            require((arm_root / name).is_file(), f"missing {arm}/{name}")
        result, audit, submission = load(arm_root / "result.json"), load(arm_root / "prediction_audit.json"), load(arm_root / "submission.json")
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"prediction audit failed: {arm}")
        recomputed = score_submission(submission, solutions, task_ids)
        require(recomputed == row["score"], f"independent score mismatch: {arm}")
        arm_hashes[arm] = {name.removesuffix(".json") + "_sha256": sha256(arm_root / name) for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")}
    selected = min(records, key=selection_key)
    receipt = {
        "schema": "nvarc-qwen2b-groupwise-final-tuned-horizon-selection-v1",
        "status": "verified",
        "endpoint_bracketed": True,
        "selection_policy": "at fixed LoRA horizon: exact tasks, macro cell accuracy, TTT seconds, fewer ID steps",
        "selected_arm": selected["arm"],
        "selected_steps": steps,
        "selected_prompt_steps": int(selected["prompt_steps"]),
        "selected_lora_learning_rate": float(selected["lora_learning_rate"]),
        "selected_prompt_learning_rate": float(selected["prompt_learning_rate"]),
        "task_ids": task_ids,
        "solutions_sha256": sha256(solutions_path),
        "records": records,
        "lora_selection_sha256": sha256(selection_path),
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
        "arm_hashes": arm_hashes,
        "solutions_opened_after_all_id_stop_predictions_frozen": True,
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
