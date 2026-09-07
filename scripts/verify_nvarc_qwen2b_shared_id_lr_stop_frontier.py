#!/usr/bin/env python3
"""Verify the label-separated shared task-ID learning-rate/stopping frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from verify_nvarc_qwen2b_taskid_long_continue import (
    TASK_RNG_SCOPE,
    TASK_SEED_ALGORITHM,
    atomic_json,
    digest,
    expected_task_seed,
    independent_score,
    load,
)


TASK_IDS = ["task_5", "task_7", "task_20", "task_24", "task_30"]
PROMPT_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
PROMPT_STEPS = (4, 8, 16, 32, 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def lr_label(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def expected_arms() -> dict[str, tuple[str, float | None, int]]:
    arms: dict[str, tuple[str, float | None, int]] = {
        "no_id_s64_db64": ("none", None, 0),
        "factorized_selected_plr1e3_ps8_db64": ("factorized", 1e-3, 8),
    }
    for learning_rate in PROMPT_LRS:
        for steps in PROMPT_STEPS:
            arms[f"shared_plr{lr_label(learning_rate)}_ps{steps}_db64"] = (
                "shared",
                learning_rate,
                steps,
            )
    return arms


def select_shared(records: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [row for row in records if row["mode"] == "shared"]
    if len(candidates) != len(PROMPT_LRS) * len(PROMPT_STEPS):
        raise ValueError("shared-ID selection does not cover the preregistered grid")
    return min(
        candidates,
        key=lambda row: (
            -int(row["task_hits"]),
            -float(row["macro_best_attempt_cell_accuracy"]),
            int(row["prompt_steps"]),
            float(row["ttt_seconds"]),
            str(row["arm"]),
        ),
    )


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    root = args.root.resolve()
    for name in ("preregistration.json", "FRONTIER_COMPLETE", "analysis.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    preregistration = load(root / "preregistration.json")
    expected = expected_arms()
    if (
        preregistration.get("schema")
        != "nvarc-qwen2b-shared-id-lr-stop-frontier-preregistration-v1"
        or preregistration.get("task_ids") != TASK_IDS
        or preregistration.get("arms") != list(expected)
        or preregistration.get("prompt_learning_rates") != list(PROMPT_LRS)
        or preregistration.get("prompt_steps") != list(PROMPT_STEPS)
        or preregistration.get("evaluator_processes_receive_solutions") is not False
        or preregistration.get("solutions_environment_variable_unset") is not True
        or preregistration.get("solutions_opened_after_all_submissions_are_finalized")
        is not True
    ):
        raise ValueError("shared-ID preregistration drift")
    for receipt in preregistration["inputs"].values():
        if digest(Path(receipt["path"])) != receipt["sha256"]:
            raise ValueError(f"shared-ID input hash drift: {receipt['path']}")

    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"shared-ID arm mismatch: {actual ^ set(expected)}")
    analysis = load(root / "analysis.json")
    if (
        analysis.get("frontier_complete") is not True
        or analysis.get("prediction_only_required") is not True
        or analysis.get("solutions_opened_after_frontier_complete") is not True
    ):
        raise ValueError("shared-ID scoring crossed the preregistered label boundary")
    analyzed = {row["arm"]: row for row in analysis.get("arms", [])}
    prediction_receipts = {
        row["arm"]: row for row in analysis.get("prediction_receipts", [])
    }
    if set(analyzed) != set(expected) or set(prediction_receipts) != set(expected):
        raise ValueError("shared-ID analysis arm coverage drift")
    solutions_path = args.solutions.resolve()
    if analysis.get("solutions_sha256") != digest(solutions_path):
        raise ValueError("shared-ID solution hash drift")
    solutions = load(solutions_path)

    matched_keys = (
        "model",
        "challenge_sha256",
        "task_ids",
        "views",
        "virtual_tokens",
        "steps",
        "train_batch_size",
        "train_examples",
        "decode_batch_size",
        "lora_learning_rate",
        "lora_r",
        "lora_alpha",
        "max_new_tokens",
        "seed",
        "injection",
        "task_rng_scope",
        "task_seed_algorithm",
    )
    reference = None
    initial_loss_by_task: dict[str, float] = {}
    records = []
    for arm, (mode, prompt_lr, prompt_steps) in expected.items():
        arm_root = root / arm
        for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        if (arm_root / "score_receipt.json").exists():
            raise ValueError(f"prediction-only shared-ID arm was scored inline: {arm}")
        result = load(arm_root / "result.json")
        config = load(arm_root / "config.json")
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered shared-ID prediction config: {arm}")
        if result.get("score") is not None or result.get("score_receipt") is not None:
            raise ValueError(f"shared-ID result contains label-derived state: {arm}")
        if result.get("status") != "complete" or result.get("task_ids") != TASK_IDS:
            raise ValueError(f"shared-ID result or task panel drift: {arm}")
        if reference is None:
            reference = result
        else:
            drift = [key for key in matched_keys if result.get(key) != reference.get(key)]
            if drift:
                raise ValueError(f"matched shared-ID recipe drift in {arm}: {drift}")
        prompt_enabled = mode != "none"
        if bool(result.get("prompt_enabled")) != prompt_enabled:
            raise ValueError(f"shared-ID arm identity drift: {arm}")
        if prompt_enabled and (
            result.get("mode") != mode
            or abs(float(result["prompt_learning_rate"]) - float(prompt_lr)) > 1e-12
            or int(result["prompt_steps"]) != prompt_steps
        ):
            raise ValueError(f"shared-ID prompt recipe drift: {arm}")
        reports = result.get("task_reports", [])
        if [row.get("task_id") for row in reports] != TASK_IDS:
            raise ValueError(f"shared-ID task receipt order drift: {arm}")
        for row in reports:
            task_id = row["task_id"]
            if (
                int(row["training_examples"]) != 64
                or int(row["support_examples_consumed"]) != 64
                or int(row["train_batch_size"]) != 1
                or int(row["optimizer_steps"]) != 64
                or int(row.get("prompt_optimizer_steps", 0))
                != (prompt_steps if prompt_enabled else 0)
                or int(row["decode_batch_size"]) != 64
                or int(row["task_seed"]) != expected_task_seed(42, task_id)
                or result.get("task_rng_scope") != TASK_RNG_SCOPE
                or result.get("task_seed_algorithm") != TASK_SEED_ALGORITHM
            ):
                raise ValueError(f"shared-ID task accounting drift: {arm} {task_id}")
            initial_loss = float(row["initial_loss"])
            if (
                task_id in initial_loss_by_task
                and abs(initial_loss - initial_loss_by_task[task_id]) > 1e-6
            ):
                raise ValueError(f"shared-ID zero-init initial-loss drift: {arm} {task_id}")
            initial_loss_by_task.setdefault(task_id, initial_loss)
        submission_path = arm_root / "submission.json"
        if digest(submission_path) != result["submission_sha256"]:
            raise ValueError(f"shared-ID submission hash mismatch: {arm}")
        receipt = prediction_receipts[arm]
        if (
            receipt["config_sha256"] != digest(arm_root / "config.json")
            or receipt["result_sha256"] != digest(arm_root / "result.json")
            or receipt["submission_sha256"] != digest(submission_path)
        ):
            raise ValueError(f"shared-ID frozen prediction receipt drift: {arm}")
        score = independent_score(load(submission_path), solutions, TASK_IDS)
        analyzed_row = analyzed[arm]
        if (
            int(score["task_hits"]) != int(analyzed_row["exact_task_count"])
            or abs(
                float(score["macro_best_attempt_cell_accuracy"])
                - float(analyzed_row["macro_best_attempt_cell_accuracy"])
            )
            > 1e-12
        ):
            raise ValueError(f"shared-ID independent score mismatch: {arm}")
        records.append(
            {
                "arm": arm,
                "mode": mode,
                "prompt_learning_rate": prompt_lr,
                "prompt_steps": prompt_steps,
                "ttt_seconds": sum(float(row["ttt_seconds"]) for row in reports),
                "decode_seconds": sum(float(row["decode_seconds"]) for row in reports),
                **score,
                "submission_sha256": result["submission_sha256"],
            }
        )

    selected = select_shared(records)
    verification = {
        "status": "verified_complete",
        "schema": "nvarc-qwen2b-shared-id-lr-stop-frontier-verification-v1",
        "root": str(root),
        "task_ids": TASK_IDS,
        "preregistration_sha256": digest(root / "preregistration.json"),
        "analysis_sha256": digest(root / "analysis.json"),
        "solutions_sha256": digest(solutions_path),
        "matched_recipe_keys": list(matched_keys),
        "selection_policy": preregistration["selection_policy"],
        "best_shared_id": selected,
        "controls": {
            row["mode"]: row for row in records if row["mode"] != "shared"
        },
        "records": records,
        "label_safety": (
            "all 22 predictions completed without a solutions path before the frontier "
            "marker; labels were opened only by the analyzer and independent verifier"
        ),
        "verifier_sha256": digest(Path(__file__).resolve()),
    }
    atomic_json(root / "verification.json", verification)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
