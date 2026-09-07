#!/usr/bin/env python3
"""Verify the 500-step NVARC task-ID gate before permitting long continuation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from verify_nvarc_qwen2b_taskid_long_continue import (
    augmentation_instance_reuse,
    atomic_json,
    digest,
    independent_score,
    verify_input_only_eval_contract,
    load,
    verify_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912, PLR0915
    root = parse_args().root.resolve()
    train_root = root / "train"
    eval_root = root / "eval_hard5_ttt64_airv16"
    for marker in (root / "SHORT_GATE_COMPLETE", train_root / "SHORT_TRAIN_COMPLETE", eval_root / "FRONTIER_COMPLETE"):
        if not marker.is_file():
            raise FileNotFoundError(marker)
    config = load(root / "config.json")
    task_ids = ["task_5", "task_7", "task_20", "task_24", "task_30"]
    if (
        config["task_ids"] != task_ids
        or not config["solutions_withheld_until_each_submission_is_finalized"]
        or config.get("evaluator_processes_receive_solutions") is not False
        or config.get("evaluator_solution_environment_variable_unset") is not True
        or config.get("solutions_opened_after_all_submissions_are_finalized") is not True
    ):
        raise ValueError("short-gate panel or label-safety receipt drift")
    experiment_root = root.parent.parent
    code_paths = {
        "trainer_sha256": experiment_root / "repo" / "train_nvarc_qwen2b_taskid_continue.py",
        "evaluator_sha256": experiment_root / "repo" / "nvarc_qwen_task_aug_embedding_lora_ttt.py",
        "eval_analyzer_sha256": experiment_root / "repo" / "analyze_nvarc_task_id_batch_frontier.py",
        "gate_analyzer_sha256": experiment_root / "repo" / "analyze_nvarc_qwen2b_short_gate.py",
        "runner_sha256": experiment_root / "repo" / "run_gh200_nvarc_qwen2b_taskid_short_gate.sh",
        "short_verifier_sha256": Path(__file__).resolve(),
        "shared_contract_verifier_sha256": experiment_root / "repo" / "verify_nvarc_qwen2b_taskid_long_continue.py",
    }
    for key, path in code_paths.items():
        if digest(path) != config[key]:
            raise ValueError(f"short-gate code hash mismatch: {key}")
    for path_key, hash_key in (
        ("base_model_manifest", "base_model_manifest_sha256"),
        ("data_index", "data_index_sha256"),
        ("memory_analysis", "memory_analysis_sha256"),
        ("lr_analysis", "lr_analysis_sha256"),
    ):
        if digest(Path(config[path_key])) != config[hash_key]:
            raise ValueError(f"short-gate input hash mismatch: {path_key}")
    verify_manifest(
        Path(config["base_model"]), load(Path(config["base_model_manifest"]))
    )
    memory_analysis = load(Path(config["memory_analysis"]))
    if (
        memory_analysis.get("status") != "complete"
        or int(memory_analysis.get("selected_batch_size", -1))
        != int(config["selected_batch_size"])
    ):
        raise ValueError("short gate did not consume the verified memory-frontier selection")
    lr_analysis = load(Path(config["lr_analysis"]))
    lr_selection = lr_analysis.get("selection") or {}
    if (
        lr_analysis.get("status") != "complete"
        or lr_analysis.get("missing_probe_configs")
        or lr_analysis.get("zero_init_parity_errors")
        or lr_analysis.get("invalid_loss_records")
        or lr_analysis.get("probe_contract_errors")
        or not math.isclose(
            float(lr_selection.get("model_learning_rate", float("nan"))),
            float(config["selected_model_learning_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or not math.isclose(
            float(lr_selection.get("best_id_learning_rate", float("nan"))),
            float(config["selected_id_learning_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("short gate did not consume a complete matched LR-frontier selection")
    local_selection = Path(config["local_id_stop_selection"])
    if digest(local_selection) != config["local_id_stop_selection_sha256"]:
        raise ValueError("local ID-stop selection hash mismatch")
    local_verification = Path(config["local_id_stop_verification"])
    if digest(local_verification) != config["local_id_stop_verification_sha256"]:
        raise ValueError("local ID-stop verification hash mismatch")
    verified_id_stop = load(local_verification)
    if (
        verified_id_stop.get("status") != "verified_complete"
        or verified_id_stop.get("selection_sha256") != config["local_id_stop_selection_sha256"]
    ):
        raise ValueError("short gate did not consume an independently verified ID-stop selection")

    train = {mode: load(train_root / mode / "result.json") for mode in ("none", "factorized")}
    for mode, result in train.items():
        if result["status"] != "complete" or not (train_root / mode / "COMPLETE").is_file():
            raise ValueError(f"short training incomplete: {mode}")
        if result["mode"] != mode or result["completed_steps"] != 500 or result["loss_count_total"] != 500:
            raise ValueError(f"short training recipe drift: {mode}")
        if result["pairs_per_instance"] != 4:
            raise ValueError(f"pairs were not grouped by augmentation ID: {mode}")
        verify_manifest(Path(result["final_model"]), result["final_model_manifest"])
    matched = (
        "model",
        "steps",
        "batch_size",
        "pairs_per_instance",
        "data_rows",
        "data_index",
        "data_files",
        "family_sha256",
        "stream_contract",
        "prompt_contract",
        "model_learning_rate",
        "max_length",
        "warmup_steps",
        "seed",
    )
    if any(train["none"][key] != train["factorized"][key] for key in matched):
        raise ValueError("short no-ID and factorized training arms are not matched")
    if abs(float(train["none"]["initial_loss_total"]) - float(train["factorized"]["initial_loss_total"])) > 1e-6:
        raise ValueError("zero-initialized ID arm changed the initial loss")
    if int(train["none"]["batch_size"]) != int(config["selected_batch_size"]):
        raise ValueError("short training batch differs from memory-frontier selection")
    if int(train["none"].get("augmentation_instance_count", -1)) != 0:
        raise ValueError("short no-ID arm unexpectedly allocated augmentation IDs")
    if int(train["factorized"].get("augmentation_instance_count", -1)) != int(
        train["factorized"]["data_rows"]
    ):
        raise ValueError("short factorized augmentation-ID table does not match episode rows")
    if any(
        abs(float(train[mode]["model_learning_rate"]) - float(config["selected_model_learning_rate"])) > 1e-12
        for mode in ("none", "factorized")
    ):
        raise ValueError("short training model LR differs from LR-frontier selection")
    if abs(float(train["factorized"]["task_learning_rate"]) - float(config["selected_id_learning_rate"])) > 1e-12:
        raise ValueError("short factorized ID LR differs from LR-frontier selection")
    for key in ("examples_seen_total", "tokens_seen_total", "loss_count_total"):
        if int(train["none"][key]) != int(train["factorized"][key]):
            raise ValueError(f"short matched compute accounting drift: {key}")
    factorized = train["factorized"]
    projection = Path(factorized["conditioning_projection"])
    audit_sidecar = train_root / "factorized" / "pretraining_conditioning.pt"
    if digest(projection) != factorized["conditioning_projection_sha256"]:
        raise ValueError("short projection hash mismatch")
    if digest(audit_sidecar) != factorized["pretraining_conditioning_sha256"]:
        raise ValueError("short audit-sidecar hash mismatch")

    expected = {
        "original_no_id",
        "continued_no_id",
        "continued_factorized_model_no_id",
        "continued_factorized_direct_ids_full64",
        "continued_factorized_local_stop_fresh_ids",
        "continued_factorized_full64_fresh_ids",
        "continued_no_id_b16_base_lr",
        "continued_factorized_b16_base_lr_fresh_ids",
        "continued_no_id_b16_linear_lr",
        "continued_factorized_b16_linear_lr_fresh_ids",
        "continued_factorized_b16_fast_id_fresh_ids",
    }
    projection_arms = {name for name in expected if name.endswith("fresh_ids")}
    direct_arms = {"continued_factorized_direct_ids_full64"}
    actual = {path.parent.name for path in eval_root.glob("*/result.json")}
    if actual != expected:
        raise ValueError(f"short eval arm mismatch: {actual ^ expected}")
    for arm in expected:
        for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
            if not (eval_root / arm / name).is_file():
                raise FileNotFoundError(eval_root / arm / name)

    analysis_path = eval_root / "analysis.json"
    analysis = load(analysis_path)
    if (
        analysis.get("frontier_complete") is not True
        or analysis.get("prediction_only_required") is not True
        or analysis.get("solutions_opened_after_frontier_complete") is not True
    ):
        raise ValueError("short scoring did not preserve the post-frontier label boundary")
    analysis_by_arm = {row["arm"]: row for row in analysis.get("arms", [])}
    prediction_receipts = {
        row["arm"]: row for row in analysis.get("prediction_receipts", [])
    }
    if set(analysis_by_arm) != expected or set(prediction_receipts) != expected:
        raise ValueError("short post-frontier analysis arm coverage drift")
    solutions_path = Path(analysis["solutions"])
    solutions_sha256 = digest(solutions_path)
    if analysis["solutions_sha256"] != solutions_sha256:
        raise ValueError("short post-frontier solution hash mismatch")
    solutions = load(solutions_path)
    records = []
    for arm in sorted(expected):
        arm_root = eval_root / arm
        result = load(arm_root / "result.json")
        pre_prediction = load(arm_root / "config.json")
        submission_path = arm_root / "submission.json"
        if "solutions" in pre_prediction or "score" in pre_prediction:
            raise ValueError(f"labels entered pre-prediction config: {arm}")
        if (
            result.get("score") is not None
            or result.get("score_receipt") is not None
            or (arm_root / "score_receipt.json").exists()
        ):
            raise ValueError(f"prediction-only short arm contains inline scoring: {arm}")
        if result["task_ids"] != task_ids or digest(submission_path) != result["submission_sha256"]:
            raise ValueError(f"short task/submission receipt drift: {arm}")
        receipt = prediction_receipts[arm]
        if (
            receipt["config_sha256"] != digest(arm_root / "config.json")
            or receipt["result_sha256"] != digest(arm_root / "result.json")
            or receipt["submission_sha256"] != digest(submission_path)
        ):
            raise ValueError(f"short frozen-prediction receipt drift: {arm}")
        verify_input_only_eval_contract(
            result,
            pre_prediction,
            expected_views=16,
            expected_decode_batch_size=16,
            expected_max_new_tokens=256,
        )
        conditioning = result.get("conditioning_checkpoint")
        if arm in projection_arms:
            if conditioning is None or Path(conditioning) != projection or result["conditioning_checkpoint_sha256"] != digest(projection):
                raise ValueError(f"projection reuse drift: {arm}")
        elif conditioning is not None:
            raise ValueError(f"non-projection ablation loaded conditioning: {arm}")
        if arm in direct_arms and not result["prompt_enabled"]:
            raise ValueError("direct fresh-ID ablation disabled its IDs")
        if str(audit_sidecar) in json.dumps(result):
            raise ValueError(f"pretraining ID rows leaked into evaluation: {arm}")
        score = independent_score(load(submission_path), solutions, task_ids)
        analyzed = analysis_by_arm[arm]
        if (
            int(score["task_hits"]) != int(analyzed["exact_task_count"])
            or int(score["total_tasks"]) != int(analyzed["task_count"])
            or abs(
                float(score["macro_best_attempt_cell_accuracy"])
                - float(analyzed["macro_best_attempt_cell_accuracy"])
            )
            > 1e-12
        ):
            raise ValueError(f"independent score mismatch: {arm}")
        records.append({"arm": arm, **score, "submission_sha256": result["submission_sha256"]})

    selection_path = root / "selection.json"
    selection = load(selection_path)
    if selection["status"] != "complete" or selection["selected_batch1_factorized_projection"] is None:
        raise ValueError("short-gate selection is incomplete")
    report = {
        "status": "verified_complete",
        "root": str(root),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "config_sha256": digest(root / "config.json"),
        "selection_sha256": digest(selection_path),
        "post_frontier_analysis_sha256": digest(analysis_path),
        "conditioning_projection_sha256": digest(projection),
        "matched_training_keys": list(matched),
        "augmentation_instance_reuse": augmentation_instance_reuse(
            seed=int(factorized["seed"]),
            steps=int(factorized["steps"]),
            batch_size=int(factorized["batch_size"]),
            pairs_per_instance=int(factorized["pairs_per_instance"]),
            row_count=int(factorized["data_rows"]),
        ),
        "label_safety": (
            "all evaluator processes ran prediction-only without a solutions path; the separate "
            "analyzer and independent verifier opened labels only after every submission was frozen"
        ),
        "private_id_safety": "full pretraining ID rows audit-only; projection arms use projection-only checkpoint with fresh IDs",
        "eval_records": records,
    }
    verification = root / "verification"
    verification.mkdir(parents=True, exist_ok=True)
    atomic_json(verification / "final_verification.json", report)
    (verification / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
