#!/usr/bin/env python3
"""Verify the label-separated shared task-ID AIRV128 frontier."""

from __future__ import annotations

# Cross-process replay is numerically nondeterministic at high task-ID learning rates.

import argparse
import json
import math
from pathlib import Path
from typing import Any

from verify_nvarc_qwen2b_shared_id_lr_stop_frontier import (
    PROMPT_LRS,
    PROMPT_STEPS,
    TASK_IDS,
    expected_arms,
    select_shared,
)
from verify_nvarc_qwen2b_taskid_long_continue import (
    TASK_RNG_SCOPE,
    TASK_SEED_ALGORITHM,
    atomic_json,
    digest,
    expected_task_seed,
    independent_score,
    load,
)
from nvarc_qwen_task_aug_embedding_lora_ttt_decode_views import (
    TRAINING_STREAM_CONTRACT,
    fixed_training_stream,
    training_stream_sha256,
)
from nvarc_qwen_task_aug_embedding_ttt import make_views


LOSS_REL_TOL = 0.15
LOSS_ABS_TOL = 0.03
AMENDMENT_SCHEMA = "nvarc-qwen2b-shared-id-airv128-prelabel-amendment-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    root = args.root.resolve()
    for name in (
        "preregistration.json",
        "protocol_amendment.json",
        "FRONTIER_COMPLETE",
        "analysis.json",
    ):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    preregistration = load(root / "preregistration.json")
    amendment_path = root / "protocol_amendment.json"
    amendment = load(amendment_path)
    expected = expected_arms()
    if (
        preregistration.get("schema")
        != "nvarc-qwen2b-shared-id-lr-stop-airv128-preregistration-v1"
        or preregistration.get("task_ids") != TASK_IDS
        or preregistration.get("arms") != list(expected)
        or preregistration.get("prompt_learning_rates") != list(PROMPT_LRS)
        or preregistration.get("prompt_steps") != list(PROMPT_STEPS)
        or preregistration.get("views") != 128
        or preregistration.get("training_view_count") != 4
        or preregistration.get("decode_view_count") != 128
        or preregistration.get("decode_batch_size") != 64
        or preregistration.get("evaluator_processes_receive_solutions") is not False
        or preregistration.get("solutions_environment_variable_unset") is not True
        or preregistration.get("solutions_opened_after_all_submissions_are_finalized")
        is not True
    ):
        raise ValueError("AIRV128 preregistration drift")
    if (
        amendment.get("schema") != AMENDMENT_SCHEMA
        or amendment.get("status") != "recorded_before_label_opening"
        or amendment.get("labels_opened") is not False
        or amendment.get("completed_prediction_arms") != 22
        or amendment.get("original_loss_drift_sanity_tolerance")
        != {"relative": 0.05, "absolute": 0.02}
        or amendment.get("amended_loss_drift_sanity_tolerance")
        != {"relative": LOSS_REL_TOL, "absolute": LOSS_ABS_TOL}
        or amendment.get("original_verifier_sha256")
        != "f020b4ed5447aac0039f06b508f122074443352152870594ea2711ae11feb708"
        or amendment.get("amended_verifier_sha256")
        != digest(Path(__file__).resolve())
        or amendment.get("original_preregistration_sha256")
        != "4d25cfa85dc926028d427d3bdb69a0cde8fa1a29481c5b2beb9c28254bd6fa51"
        or preregistration.get("protocol_amendment_sha256")
        != digest(amendment_path)
        or preregistration.get("loss_drift_sanity_tolerance")
        != {"relative": LOSS_REL_TOL, "absolute": LOSS_ABS_TOL}
    ):
        raise ValueError("AIRV128 pre-label amendment drift")
    for receipt in preregistration["inputs"].values():
        if digest(Path(receipt["path"])) != receipt["sha256"]:
            raise ValueError(f"AIRV128 input hash drift: {receipt['path']}")
    screening_path = Path(preregistration["screening_root"]) / "verification.json"
    screening = load(screening_path)
    if (
        screening.get("status") != "verified_complete"
        or digest(screening_path) != preregistration["screening_verification_sha256"]
    ):
        raise ValueError("AIRV4 screening receipt drift")

    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"AIRV128 arm mismatch: {actual ^ set(expected)}")
    analysis = load(root / "analysis.json")
    if (
        analysis.get("frontier_complete") is not True
        or analysis.get("prediction_only_required") is not True
        or analysis.get("solutions_opened_after_frontier_complete") is not True
    ):
        raise ValueError("AIRV128 scoring crossed the preregistered label boundary")
    analyzed = {row["arm"]: row for row in analysis.get("arms", [])}
    prediction_receipts = {
        row["arm"]: row for row in analysis.get("prediction_receipts", [])
    }
    if set(analyzed) != set(expected) or set(prediction_receipts) != set(expected):
        raise ValueError("AIRV128 analysis arm coverage drift")
    solutions_path = args.solutions.resolve()
    if analysis.get("solutions_sha256") != digest(solutions_path):
        raise ValueError("AIRV128 solution hash drift")
    solutions = load(solutions_path)
    challenges_path = Path(preregistration["inputs"]["CHALLENGES"]["path"])
    challenges = load(challenges_path)
    decode_views = make_views(128, 42)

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
    records: list[dict[str, Any]] = []
    for arm, (mode, prompt_lr, prompt_steps) in expected.items():
        arm_root = root / arm
        for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        if (arm_root / "score_receipt.json").exists():
            raise ValueError(f"AIRV128 arm was scored inline: {arm}")
        result = load(arm_root / "result.json")
        config = load(arm_root / "config.json")
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered AIRV128 prediction config: {arm}")
        if result.get("score") is not None or result.get("score_receipt") is not None:
            raise ValueError(f"AIRV128 result contains label-derived state: {arm}")
        if result.get("status") != "complete" or result.get("task_ids") != TASK_IDS:
            raise ValueError(f"AIRV128 result or task panel drift: {arm}")
        if (
            len(result.get("views", [])) != 128
            or int(result.get("training_view_count", 0)) != 4
            or int(result.get("decode_view_count", 0)) != 128
            or result.get("training_views") != result.get("views", [])[:4]
            or result.get("training_stream_contract") != TRAINING_STREAM_CONTRACT
            or int(result.get("decode_batch_size", 0)) != 64
        ):
            raise ValueError(f"AIRV128 decode recipe drift: {arm}")
        if reference is None:
            reference = result
        else:
            drift = [key for key in matched_keys if result.get(key) != reference.get(key)]
            if drift:
                raise ValueError(f"matched AIRV128 recipe drift in {arm}: {drift}")
        prompt_enabled = mode != "none"
        if bool(result.get("prompt_enabled")) != prompt_enabled:
            raise ValueError(f"AIRV128 arm identity drift: {arm}")
        if prompt_enabled and (
            result.get("mode") != mode
            or abs(float(result["prompt_learning_rate"]) - float(prompt_lr)) > 1e-12
            or int(result["prompt_steps"]) != prompt_steps
        ):
            raise ValueError(f"AIRV128 prompt recipe drift: {arm}")
        reports = result.get("task_reports", [])
        if [row.get("task_id") for row in reports] != TASK_IDS:
            raise ValueError(f"AIRV128 task receipt order drift: {arm}")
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
                raise ValueError(f"AIRV128 task accounting drift: {arm} {task_id}")
            initial_loss = float(row["initial_loss"])
            if (
                task_id in initial_loss_by_task
                and abs(initial_loss - initial_loss_by_task[task_id]) > 1e-6
            ):
                raise ValueError(f"AIRV128 zero-init initial-loss drift: {arm} {task_id}")
            initial_loss_by_task.setdefault(task_id, initial_loss)
        screening_result = load(
            Path(preregistration["screening_root"]) / arm / "result.json"
        )
        screening_reports = {
            row["task_id"]: row for row in screening_result.get("task_reports", [])
        }
        for row in reports:
            source = screening_reports.get(row["task_id"])
            expected_stream_hash = training_stream_sha256(
                fixed_training_stream(
                    challenges[row["task_id"]]["train"],
                    decode_views,
                    64,
                    4,
                )
            )
            if (
                source is None
                or row.get("training_stream_sha256") != expected_stream_hash
                or result.get("training_stream_sha256_by_task", {}).get(row["task_id"])
                != expected_stream_hash
                or abs(float(row["initial_loss"]) - float(source["initial_loss"])) > 1e-6
                or not math.isclose(
                    float(row["final_loss"]),
                    float(source["final_loss"]),
                    rel_tol=LOSS_REL_TOL,
                    abs_tol=LOSS_ABS_TOL,
                )
            ):
                raise ValueError(
                    f"AIRV128 TTT state drift from fixed AIRV4 training stream: "
                    f"{arm} {row['task_id']}"
                )
        submission_path = arm_root / "submission.json"
        if digest(submission_path) != result["submission_sha256"]:
            raise ValueError(f"AIRV128 submission hash mismatch: {arm}")
        receipt = prediction_receipts[arm]
        if (
            receipt["config_sha256"] != digest(arm_root / "config.json")
            or receipt["result_sha256"] != digest(arm_root / "result.json")
            or receipt["submission_sha256"] != digest(submission_path)
        ):
            raise ValueError(f"AIRV128 frozen prediction receipt drift: {arm}")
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
            raise ValueError(f"AIRV128 independent score mismatch: {arm}")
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
        "schema": "nvarc-qwen2b-shared-id-lr-stop-airv128-verification-v1",
        "root": str(root),
        "task_ids": TASK_IDS,
        "views": 128,
        "training_view_count": 4,
        "decode_view_count": 128,
        "training_stream_receipts_verified": True,
        "loss_drift_sanity_tolerance": {
            "relative": LOSS_REL_TOL,
            "absolute": LOSS_ABS_TOL,
        },
        "protocol_amendment_sha256": digest(amendment_path),
        "decode_batch_size": 64,
        "preregistration_sha256": digest(root / "preregistration.json"),
        "analysis_sha256": digest(root / "analysis.json"),
        "screening_verification_sha256": digest(screening_path),
        "solutions_sha256": digest(solutions_path),
        "matched_recipe_keys": list(matched_keys),
        "selection_policy": preregistration["selection_policy"],
        "best_shared_id": selected,
        "controls": {
            row["mode"]: row for row in records if row["mode"] != "shared"
        },
        "records": records,
        "label_safety": (
            "all 22 AIRV128 predictions completed without a solutions path before "
            "the frontier marker; labels were opened only by the analyzer and verifier"
        ),
        "verifier_sha256": digest(Path(__file__).resolve()),
    }
    atomic_json(root / "verification.json", verification)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
