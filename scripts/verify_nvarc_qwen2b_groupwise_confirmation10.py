#!/usr/bin/env python3
"""Verify the disjoint selected-recipe NVARC Qwen groupwise confirmation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission
from nvarc_qwen_groupwise_task_id_lora_ttt import consecutive_groups, derive_group_seed
from nvarc_qwen_task_aug_embedding_ttt import atomic_json
from verify_nvarc_qwen2b_groupwise_frontier import LABEL_SAFETY, digest, load


TASK_IDS = [
    "task_1", "task_2", "task_6", "task_9", "task_10",
    "task_11", "task_12", "task_13", "task_14", "task_16",
]
DEVELOPMENT_TASK_IDS = {
    "task_3", "task_4", "task_5", "task_7", "task_8",
    "task_15", "task_20", "task_24", "task_29", "task_30",
}
RECIPES = {
    "no_id_g5_selected": (5, 2.5e-4, False, 5e-3, 0),
    "factorized_g5_selected": (5, 5e-4, True, 5e-3, 8),
    "no_id_g10_selected": (10, 1e-3, False, 1e-2, 0),
    "factorized_g10_selected": (10, 5e-4, True, 1e-2, 8),
}
STEPS = 64
VIEWS = 4
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def close(left: Any, right: float, label: str) -> None:
    if not math.isclose(float(left), right, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label}: {left} != {right}")


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    root = args.root.resolve()
    marker = root / "FRONTIER_COMPLETE"
    prereg_path = root / "frontier_config.json"
    analysis_path = root / "analysis.json"
    for path in (marker, prereg_path, analysis_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    prereg = load(prereg_path)
    if (
        prereg.get("schema") != "nvarc-qwen2b-groupwise-confirmation10-preregistration-v1"
        or prereg.get("task_ids") != TASK_IDS
        or set(prereg.get("development_task_ids", [])) != DEVELOPMENT_TASK_IDS
        or prereg.get("solutions_not_opened_or_hashed") is not True
        or prereg.get("recipes") != {
            name: {
                "task_group_size": group_size,
                "lora_learning_rate": lora_lr,
                "prompt_enabled": prompt_enabled,
                "prompt_learning_rate": prompt_lr,
                "prompt_steps": prompt_steps,
            }
            for name, (group_size, lora_lr, prompt_enabled, prompt_lr, prompt_steps)
            in RECIPES.items()
        }
    ):
        raise ValueError("confirmation preregistration drift")
    if set(TASK_IDS) & DEVELOPMENT_TASK_IDS:
        raise ValueError("development/confirmation panel overlap")

    repo = Path(prereg["repo"]).resolve()
    frozen_code = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py",
        "groupwise_dependency_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
        "runner_sha256": repo / "scripts/run_local_nvarc_qwen2b_groupwise_confirmation10.sh",
    }
    for key, path in frozen_code.items():
        if prereg.get(key) != digest(path):
            raise ValueError(f"frozen code hash mismatch: {key}")
    challenge_path = Path(prereg["challenges"]).resolve()
    model_path = Path(prereg["model"]).resolve()
    for key, path in (
        ("challenge_sha256", challenge_path),
        ("model_config_sha256", model_path / "config.json"),
        ("model_weights_sha256", model_path / "model.safetensors"),
    ):
        if prereg.get(key) != digest(path):
            raise ValueError(f"frozen input hash mismatch: {key}")

    challenges = load(challenge_path)
    eligible = [
        task_id for task_id, task in challenges.items()
        if task_id not in DEVELOPMENT_TASK_IDS
        and len(task["train"]) == 4 and len(task["test"]) == 1
        and all("output" not in query for query in task["test"])
    ]
    eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
    if eligible[:10] != TASK_IDS:
        raise ValueError("challenge-only confirmation selection drift")

    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(RECIPES):
        raise ValueError(f"arm mismatch: {actual ^ set(RECIPES)}")
    analysis = load(analysis_path)
    analyzed = {row["arm"]: row for row in analysis.get("records", [])}
    if (
        analysis.get("status") != "complete"
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        or analysis.get("task_ids") != TASK_IDS
        or set(analyzed) != set(RECIPES)
        or analysis_path.stat().st_mtime_ns < marker.stat().st_mtime_ns
    ):
        raise ValueError("post-frontier analysis drift")

    expected_usage = {
        str(view): {str(pair): 4 for pair in range(4)} for view in range(VIEWS)
    }
    frozen = {}
    initial_losses: dict[tuple[str, ...], float] = {}
    for arm, recipe in RECIPES.items():
        group_size, lora_lr, prompt_enabled, prompt_lr, prompt_steps = recipe
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        if (
            (arm_root / "FAILED").exists()
            or (arm_root / "score_receipt.json").exists()
            or "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
        ):
            raise ValueError(f"failure or label leak: {arm}")
        if config != {key: result[key] for key in config}:
            raise ValueError(f"config/result drift: {arm}")
        if (
            result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or set(submission) != set(TASK_IDS)
            or int(result.get("task_group_size", -1)) != group_size
            or int(result.get("physical_batch_size_full_group", -1)) != group_size
            or int(result.get("steps_per_group", -1)) != STEPS
            or int(result.get("training_examples_per_task", -1)) != STEPS
            or bool(result.get("prompt_enabled")) != prompt_enabled
        ):
            raise ValueError(f"selected recipe drift: {arm}")
        close(result["lora_learning_rate"], lora_lr, f"LoRA LR {arm}")
        close(result["prompt_learning_rate"], prompt_lr, f"prompt LR {arm}")
        if int(result.get("prompt_steps", -1)) != prompt_steps:
            raise ValueError(f"prompt horizon drift: {arm}")

        expected_groups = consecutive_groups(TASK_IDS, group_size)
        groups = result.get("group_reports", [])
        if [row.get("task_ids") for row in groups] != expected_groups:
            raise ValueError(f"partition drift: {arm}")
        for group_index, (group, row) in enumerate(zip(expected_groups, groups, strict=True)):
            if (
                int(row.get("group_seed", -1)) != derive_group_seed(SEED, group)
                or int(row.get("optimizer_steps", -1)) != STEPS
                or int(row.get("prompt_optimizer_steps", -1)) != prompt_steps
                or int(row.get("training_examples", -1)) != STEPS * len(group)
                or int(row.get("training_examples_per_task", -1)) != STEPS
                or row.get("task_view_pair_example_counts")
                != {task_id: expected_usage for task_id in group}
            ):
                raise ValueError(f"compute/stream drift: {arm} group {group_index}")
            for field in ("ttt_seconds", "decode_seconds", "ttt_peak_allocated_bytes", "decode_peak_allocated_bytes"):
                value = float(row.get(field, float("nan")))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid resource metric: {arm} {field}")
            group_key = tuple(group)
            initial = float(row["initial_loss"])
            if group_key in initial_losses and abs(initial - initial_losses[group_key]) > 1e-6:
                raise ValueError(f"zero-initialization parity drift: {arm}")
            initial_losses.setdefault(group_key, initial)

        submission_path = arm_root / "submission.json"
        if result.get("submission_sha256") != digest(submission_path):
            raise ValueError(f"submission hash drift: {arm}")
        artifact_names = ("config.json", "result.json", "submission.json", "COMPLETE")
        if max(
            (arm_root / name).stat().st_mtime_ns for name in artifact_names
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        analyzed_row = analyzed[arm]
        hashes = analyzed_row.get("hashes", {})
        if (
            hashes.get("config_sha256") != digest(arm_root / "config.json")
            or hashes.get("result_sha256") != digest(arm_root / "result.json")
            or hashes.get("submission_sha256") != digest(submission_path)
        ):
            raise ValueError(f"frozen analysis hashes drift: {arm}")
        frozen[arm] = (result, submission, analyzed_row)

    solutions_path = args.solutions.resolve()
    solutions_sha = digest(solutions_path)
    if analysis.get("solutions") != str(solutions_path) or analysis.get("solutions_sha256") != solutions_sha:
        raise ValueError("solutions receipt drift")
    solutions = load(solutions_path)
    records = []
    for arm in RECIPES:
        result, submission, analyzed_row = frozen[arm]
        score = score_submission(submission, solutions, TASK_IDS)
        if analyzed_row.get("score") != score:
            raise ValueError(f"independent score mismatch: {arm}")
        groups = result["group_reports"]
        records.append({
            "arm": arm,
            "task_group_size": result["task_group_size"],
            "prompt_enabled": result["prompt_enabled"],
            "lora_learning_rate": result["lora_learning_rate"],
            "prompt_learning_rate": result["prompt_learning_rate"],
            "global_optimizer_updates": sum(int(row["optimizer_steps"]) for row in groups),
            "training_examples": sum(int(row["training_examples"]) for row in groups),
            "ttt_seconds": sum(float(row["ttt_seconds"]) for row in groups),
            "peak_ttt_allocated_bytes": max(int(row["ttt_peak_allocated_bytes"]) for row in groups),
            "score": score,
            "submission_sha256": result["submission_sha256"],
        })

    report = {
        "schema": "nvarc-qwen2b-groupwise-confirmation10-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
        "development_panel_disjoint": True,
        "solutions_sha256": solutions_sha,
        "frontier_config_sha256": digest(prereg_path),
        "analysis_sha256": digest(analysis_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "records": records,
    }
    atomic_json(root / "verification.json", report)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
