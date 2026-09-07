#!/usr/bin/env python3
"""Verify a label-free NVARC Qwen2B private-test prediction run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from verify_nvarc_qwen2b_taskid_long_continue import (
    INPUT_ONLY_PROMPT_CONTRACT,
    TASK_RNG_SCOPE,
    TASK_SEED_ALGORITHM,
    TASK_VIEW_ID_CONTRACT,
    atomic_json,
    digest,
    expected_task_seed,
    expected_view_descriptors,
    load,
    verify_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def validate_grid(value: Any) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError("prediction grid is empty or not a list")
    width = len(value[0]) if isinstance(value[0], list) else 0
    if width < 1:
        raise ValueError("prediction grid has no columns")
    for row in value:
        if (
            not isinstance(row, list)
            or len(row) != width
            or any(type(cell) is not int or not 0 <= cell <= 9 for cell in row)
        ):
            raise ValueError("prediction grid is ragged or contains invalid cells")


def validate_submission(
    submission: dict[str, Any], challenges: dict[str, Any], task_ids: list[str]
) -> None:
    if set(submission) != set(task_ids):
        raise ValueError("private submission task coverage drift")
    for task_id in task_ids:
        outputs = submission[task_id]
        queries = challenges[task_id].get("test") or []
        if len(outputs) != len(queries):
            raise ValueError(f"private submission query coverage drift: {task_id}")
        for output in outputs:
            if set(output) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"private submission attempt schema drift: {task_id}")
            validate_grid(output["attempt_1"])
            validate_grid(output["attempt_2"])


def main() -> int:  # noqa: PLR0912, PLR0915
    root = parse_args().root.resolve()
    wrapper_config_path = root / "private_run_config.json"
    prediction_root = root / "prediction"
    wrapper = load(wrapper_config_path)
    result_path = prediction_root / "result.json"
    config_path = prediction_root / "config.json"
    submission_path = prediction_root / "submission.json"
    for path in (
        prediction_root / "COMPLETE",
        result_path,
        config_path,
        submission_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (prediction_root / "score_receipt.json").exists():
        raise ValueError("private prediction unexpectedly contains a score receipt")

    required_wrapper = {
        "schema": "nvarc_qwen2b_private_prediction_v1",
        "solutions_argument_supported_by_wrapper": False,
        "solutions_environment_variable_unset": True,
        "fresh_private_task_ids": True,
    }
    drift = {
        key: {"expected": expected, "actual": wrapper.get(key)}
        for key, expected in required_wrapper.items()
        if wrapper.get(key) != expected
    }
    if drift:
        raise ValueError(f"private wrapper safety receipt drift: {drift}")
    runner = Path(wrapper["runner"])
    if digest(runner) != wrapper["runner_sha256"]:
        raise ValueError("private runner code hash mismatch")
    shared_contract = Path(wrapper["shared_contract_verifier"])
    expected_shared_contract = (
        Path(__file__).resolve().parent / "verify_nvarc_qwen2b_taskid_long_continue.py"
    )
    if (
        shared_contract.resolve() != expected_shared_contract
        or digest(shared_contract) != wrapper["shared_contract_verifier_sha256"]
    ):
        raise ValueError("private shared-contract verifier hash mismatch")

    evaluator = Path(wrapper["evaluator"])
    if digest(evaluator) != wrapper["evaluator_sha256"]:
        raise ValueError("private evaluator code hash mismatch")
    if digest(Path(__file__).resolve()) != wrapper["verifier_sha256"]:
        raise ValueError("private verifier code hash mismatch")
    challenges_path = Path(wrapper["challenges"])
    if digest(challenges_path) != wrapper["challenges_sha256"]:
        raise ValueError("private challenge hash mismatch")
    challenges = load(challenges_path)
    task_ids = sorted(challenges)
    if task_ids != wrapper["task_ids"]:
        raise ValueError("private challenge task list drift")
    for task_id, task in challenges.items():
        for query in task.get("test") or []:
            if set(query) != {"input"}:
                raise ValueError(f"private challenge contains a test output: {task_id}")
    decode_batch_size = int(wrapper["decode_batch_size"])
    if decode_batch_size < 1:
        raise ValueError("private decode batch size must be positive")

    model = Path(wrapper["model"])
    model_manifest_path = model / "SHA256_MANIFEST.json"
    if digest(model_manifest_path) != wrapper["model_manifest_sha256"]:
        raise ValueError("private model-manifest hash mismatch")
    verify_manifest(model, load(model_manifest_path))

    selection_path_value = wrapper.get("selection_verification")
    selection_runner_value = wrapper.get("selection_runner")
    selection_hash_value = wrapper.get("selection_verification_sha256")
    selection_runner_hash_value = wrapper.get("selection_runner_sha256")
    selection_values = (
        selection_path_value,
        selection_runner_value,
        selection_hash_value,
        selection_runner_hash_value,
    )
    if any(value is not None for value in selection_values) and not all(
        value is not None for value in selection_values
    ):
        raise ValueError("private selected-replay provenance is only partially populated")
    if selection_path_value is not None:
        selection_path = Path(selection_path_value)
        selection_runner = Path(selection_runner_value)
        if digest(selection_path) != selection_hash_value:
            raise ValueError("private selection-verification hash mismatch")
        if digest(selection_runner) != selection_runner_hash_value:
            raise ValueError("private selection-runner hash mismatch")
        selection_verification = load(selection_path)
        selection = selection_verification.get("private_selection") or {}
        selected_recipe = selection.get("recipe") or {}
        selected_implementation = selection.get("implementation") or {}
        if (
            selection_verification.get("status") not in {"verified", "verified_complete"}
            or selection.get("selection_uses_private_labels") is not False
            or selected_implementation.get("runner_sha256") != wrapper["runner_sha256"]
            or selected_implementation.get("selection_runner_sha256")
            != selection_runner_hash_value
        ):
            raise ValueError("private selected-replay provenance contract drift")
        expected_selected_recipe = {
            "model": str(model),
            "model_manifest_sha256": wrapper["model_manifest_sha256"],
            "conditioning_mode": wrapper["conditioning_mode"],
            "conditioning_projection": wrapper["conditioning_projection"],
            "conditioning_projection_sha256": wrapper[
                "conditioning_projection_sha256"
            ],
            "train_batch_size": int(wrapper["train_batch_size"]),
            "decode_batch_size": decode_batch_size,
            "lora_learning_rate": float(wrapper["lora_learning_rate"]),
            "prompt_learning_rate": float(wrapper["prompt_learning_rate"]),
            "prompt_steps": int(wrapper["prompt_steps"]),
        }
        selected_recipe_drift = {
            key: {"expected": expected, "actual": selected_recipe.get(key)}
            for key, expected in expected_selected_recipe.items()
            if selected_recipe.get(key) != expected
        }
        if selected_recipe_drift:
            raise ValueError(
                f"private selected recipe does not match executed recipe: "
                f"{selected_recipe_drift}"
            )

    result = load(result_path)
    config = load(config_path)
    if (
        result.get("status") != "complete"
        or result.get("score") is not None
        or result.get("score_receipt") is not None
        or "solutions" in config
        or "score" in config
    ):
        raise ValueError("private prediction contains label-derived state")
    expected_views = expected_view_descriptors(int(wrapper["views"]), 42)
    expected_fields = {
        "model": str(model.resolve()),
        "challenges": str(challenges_path.resolve()),
        "challenge_sha256": digest(challenges_path),
        "task_ids": task_ids,
        "mode": "factorized",
        "steps": 64,
        "train_examples": 64,
        "train_batch_size": int(wrapper["train_batch_size"]),
        "decode_batch_size": decode_batch_size,
        "views": expected_views,
        "virtual_tokens": 1,
        "max_new_tokens": 920,
        "adaptation_cache_role": "write",
        "adaptation_cache_root": str((root / "adaptation_cache").resolve()),
        "prompt_learning_rate": float(wrapper["prompt_learning_rate"]),
        "prompt_steps": int(wrapper["prompt_steps"]),
        "lora_learning_rate": float(wrapper["lora_learning_rate"]),
        "lora_r": 16,
        "lora_alpha": 16,
        "seed": 42,
        "prompt_contract": INPUT_ONLY_PROMPT_CONTRACT,
        "ttt_contract": TASK_VIEW_ID_CONTRACT,
        "task_rng_scope": TASK_RNG_SCOPE,
        "task_seed_algorithm": TASK_SEED_ALGORITHM,
        "injection": "additive",
    }
    for label, payload in (("config", config), ("result", result)):
        drift = {
            key: {"expected": expected, "actual": payload.get(key)}
            for key, expected in expected_fields.items()
            if payload.get(key) != expected
        }
        if drift:
            raise ValueError(f"private {label} recipe drift: {drift}")

    mode = wrapper["conditioning_mode"]
    conditioning = result.get("conditioning_checkpoint")
    config_conditioning = config.get("conditioning_checkpoint")
    if mode == "no-id":
        if (
            result.get("prompt_enabled") is not False
            or config.get("prompt_enabled") is not False
            or conditioning is not None
            or config_conditioning is not None
            or int(result.get("prompt_trainable_parameters", -1)) != 0
        ):
            raise ValueError("private no-ID mode unexpectedly enabled conditioning")
    elif mode == "fresh-direct":
        if (
            result.get("prompt_enabled") is not True
            or config.get("prompt_enabled") is not True
            or conditioning is not None
            or config_conditioning is not None
            or int(result.get("prompt_trainable_parameters", 0)) <= 0
        ):
            raise ValueError("private direct-ID mode drift")
        if "fresh direct-width" not in result.get("conditioning_reuse_contract", ""):
            raise ValueError("private direct-ID fresh-row contract missing")
    elif mode == "fresh-projected":
        projection = Path(wrapper["conditioning_projection"])
        if (
            result.get("prompt_enabled") is not True
            or config.get("prompt_enabled") is not True
            or Path(conditioning) != projection
            or Path(config_conditioning) != projection
            or result.get("conditioning_checkpoint_sha256") != digest(projection)
            or config.get("conditioning_checkpoint_sha256") != digest(projection)
            or wrapper["conditioning_projection_sha256"] != digest(projection)
        ):
            raise ValueError("private projected-ID checkpoint drift")
        if "fresh zero task and task-view rows per task" not in result.get(
            "conditioning_reuse_contract", ""
        ):
            raise ValueError("private projected-ID fresh-row contract missing")
    else:
        raise ValueError(f"unknown private conditioning mode: {mode}")
    if int(result.get("lora_trainable_parameters", 0)) <= 0:
        raise ValueError("private prediction did not train a LoRA adapter")
    if "pretraining_conditioning.pt" in json.dumps({"wrapper": wrapper, "result": result}):
        raise ValueError("private prediction references the pretraining ID table")

    expected_updates = math.ceil(64 / int(wrapper["train_batch_size"]))
    reports = result.get("task_reports", [])
    report_ids = [report.get("task_id") for report in reports]
    if report_ids != task_ids:
        raise ValueError("private task-report coverage drift")
    cache_root = (root / "adaptation_cache").resolve()
    for report in reports:
        task_id = report["task_id"]
        cache_path = Path(report["adaptation_cache_path"])
        support_pair_count = len(challenges[task_id].get("train") or [])
        pair_counts = report.get("support_pair_example_counts")
        if (
            report.get("all_support_pairs_consumed") is not True
            or not isinstance(pair_counts, list)
            or len(pair_counts) != support_pair_count
            or any(int(count) < 1 for count in pair_counts)
            or sum(int(count) for count in pair_counts) != 64
        ):
            raise ValueError(f"private full support-pair coverage proof drift: {task_id}")
        if (
            int(report["support_pairs"]) != support_pair_count
            or int(report["support_examples_consumed"]) != 64
            or int(report["training_examples"]) != 64
            or int(report["train_batch_size"]) != int(wrapper["train_batch_size"])
            or int(report["optimizer_steps"]) != expected_updates
            or int(report["prompt_optimizer_steps"])
            != (0 if mode == "no-id" else min(int(wrapper["prompt_steps"]), expected_updates))
            or int(report["task_seed"]) != expected_task_seed(42, task_id)
            or cache_path.parent.resolve() != cache_root
            or not cache_path.is_file()
            or digest(cache_path) != report["adaptation_cache_sha256"]
            or int(report["decode_batch_size"]) != decode_batch_size
            or int(report["requested_views"])
            != 128 * len(challenges[task_id].get("test") or [])
        ):
            raise ValueError(f"private task-local adaptation receipt drift: {task_id}")

    submission = load(submission_path)
    validate_submission(submission, challenges, task_ids)
    if digest(submission_path) != result["submission_sha256"]:
        raise ValueError("private submission hash mismatch")
    receipt = {
        "status": "verified_private_prediction",
        "root": str(root),
        "conditioning_mode": mode,
        "task_count": len(task_ids),
        "query_count": sum(len(challenges[task_id]["test"]) for task_id in task_ids),
        "challenge_sha256": digest(challenges_path),
        "model_manifest_sha256": digest(model_manifest_path),
        "conditioning_projection_sha256": wrapper.get("conditioning_projection_sha256"),
        "submission": str(submission_path),
        "submission_sha256": digest(submission_path),
        "wrapper_config_sha256": digest(wrapper_config_path),
        "config_sha256": digest(config_path),
        "result_sha256": digest(result_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "selection_verification_sha256": selection_hash_value,
        "selection_runner_sha256": selection_runner_hash_value,
        "recipe": {
            "train_batch_size": int(wrapper["train_batch_size"]),
            "decode_batch_size": decode_batch_size,
            "views": int(wrapper["views"]),
            "lora_learning_rate": float(wrapper["lora_learning_rate"]),
            "prompt_learning_rate": float(wrapper["prompt_learning_rate"]),
            "prompt_steps": int(wrapper["prompt_steps"]),
            "max_new_tokens": int(wrapper["max_new_tokens"]),
            "seed": int(wrapper["seed"]),
        },
        "implementation": {
            "runner_sha256": wrapper["runner_sha256"],
            "evaluator_sha256": wrapper["evaluator_sha256"],
            "shared_contract_verifier_sha256": wrapper[
                "shared_contract_verifier_sha256"
            ],
        },
        "label_safety": "verifier accepts no solution path; prediction contains no score state",
        "id_safety": (
            "pretraining ID tables absent; fresh task/task-view rows initialized independently "
            "for every private task"
        ),
        "support_safety": (
            "challenge-only verification proves every provided support pair contributed at "
            "least one TTT example for every private task"
        ),
    }
    atomic_json(root / "private_prediction_receipt.json", receipt)
    (root / "PRIVATE_PREDICTION_COMPLETE").touch()
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
