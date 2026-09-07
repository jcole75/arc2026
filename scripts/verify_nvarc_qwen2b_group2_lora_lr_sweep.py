#!/usr/bin/env python3
"""Verify the label-sealed group-2 shared-LoRA LR sweep."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from nvarc_qwen_groupwise_task_id_lora_ttt import consecutive_groups, derive_group_seed
from nvarc_qwen_task_aug_embedding_ttt import atomic_json
from verify_nvarc_qwen2b_groupwise_frontier import (
    LABEL_SAFETY,
    SEED,
    TASK_IDS,
    digest,
    independent_score,
    load,
)


LORA_LRS = (5e-5, 7.5e-5, 1e-4, 1.5e-4, 2e-4)
STEPS = 64
GROUP_SIZE = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def lr_label(value: float) -> str:
    return f"{value:.6f}".rstrip("0").replace(".", "p")


def expected_arms() -> dict[str, tuple[float, bool]]:
    return {
        f"{family}_g2_lora_{lr_label(lr)}": (lr, family == "factorized")
        for lr in LORA_LRS
        for family in ("no_id", "factorized")
    }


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
        prereg.get("schema") != "nvarc-qwen2b-group2-lora-lr-preregistration-v1"
        or prereg.get("task_ids") != TASK_IDS
        or prereg.get("lora_learning_rates") != list(LORA_LRS)
        or prereg.get("solutions_not_opened_or_hashed") is not True
    ):
        raise ValueError("preregistration drift")
    repo = Path(prereg["repo"]).resolve()
    frozen_code = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py",
        "groupwise_dependency_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
        "shared_verifier_dependency_sha256": repo / "scripts/verify_nvarc_qwen2b_groupwise_frontier.py",
        "runner_sha256": repo / "scripts/run_local_nvarc_qwen2b_group2_lora_lr_sweep.sh",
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

    expected = expected_arms()
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"arm mismatch: {actual ^ set(expected)}")
    analysis = load(analysis_path)
    if (
        analysis.get("status") != "complete"
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        or analysis.get("task_ids") != TASK_IDS
    ):
        raise ValueError("analysis receipt drift")
    analyzed = {row["arm"]: row for row in analysis["records"]}
    if set(analyzed) != set(expected):
        raise ValueError("analysis arm mismatch")

    expected_groups = consecutive_groups(TASK_IDS, GROUP_SIZE)
    expected_usage = {
        str(view): {str(pair): 4 for pair in range(4)} for view in range(4)
    }
    first_losses: dict[tuple[float, int], float] = {}
    solutions_path = args.solutions.resolve()
    if analysis.get("solutions") != str(solutions_path):
        raise ValueError("solutions path drift")
    solutions_sha = digest(solutions_path)
    if analysis.get("solutions_sha256") != solutions_sha:
        raise ValueError("solutions hash drift")
    solutions = load(solutions_path)
    records = []

    for arm, (lora_lr, prompt_enabled) in expected.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        if (arm_root / "FAILED").exists() or (arm_root / "score_receipt.json").exists():
            raise ValueError(f"failed or inline-scored arm: {arm}")
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        if "solutions" in config or result.get("score") is not None:
            raise ValueError(f"label leak: {arm}")
        if config.get("label_safety") != LABEL_SAFETY:
            raise ValueError(f"label-safety drift: {arm}")
        if (
            result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or int(result.get("task_group_size", -1)) != GROUP_SIZE
            or int(result.get("physical_batch_size_full_group", -1)) != GROUP_SIZE
            or int(result.get("steps_per_group", -1)) != STEPS
            or int(result.get("training_examples_per_task", -1)) != STEPS
            or bool(result.get("prompt_enabled")) != prompt_enabled
            or set(submission) != set(TASK_IDS)
        ):
            raise ValueError(f"recipe drift: {arm}")
        close(result["lora_learning_rate"], lora_lr, f"LoRA LR {arm}")
        close(result["prompt_learning_rate"], 0.002, f"prompt LR {arm}")
        expected_prompt_steps = 8 if prompt_enabled else 0
        if int(result.get("prompt_steps", -1)) != expected_prompt_steps:
            raise ValueError(f"prompt steps drift: {arm}")
        groups = result["group_reports"]
        if [row["task_ids"] for row in groups] != expected_groups:
            raise ValueError(f"partition drift: {arm}")
        for group_index, (task_group, row) in enumerate(zip(expected_groups, groups, strict=True)):
            if (
                int(row["group_index"]) != group_index
                or int(row["group_seed"]) != derive_group_seed(SEED, task_group)
                or int(row["optimizer_steps"]) != STEPS
                or int(row["training_examples"]) != STEPS * len(task_group)
                or row["task_view_pair_example_counts"]
                != {task_id: expected_usage for task_id in task_group}
            ):
                raise ValueError(f"group accounting drift: {arm} group {group_index}")
            parity_key = (lora_lr, group_index)
            initial = float(row["initial_loss"])
            if parity_key in first_losses and abs(initial - first_losses[parity_key]) > 1e-6:
                raise ValueError(f"zero-init parity drift: {arm} group {group_index}")
            first_losses.setdefault(parity_key, initial)
        if sum(int(row["training_examples"]) for row in groups) != STEPS * len(TASK_IDS):
            raise ValueError(f"total compute drift: {arm}")
        if result.get("submission_sha256") != digest(arm_root / "submission.json"):
            raise ValueError(f"submission hash drift: {arm}")
        artifact_names = ("config.json", "result.json", "submission.json", "COMPLETE")
        if max(
            (arm_root / name).stat().st_mtime_ns for name in artifact_names
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after marker: {arm}")
        row = analyzed[arm]
        if row["score"] != independent_score(submission, solutions):
            raise ValueError(f"independent score mismatch: {arm}")
        records.append({
            "arm": arm,
            "lora_learning_rate": lora_lr,
            "prompt_enabled": prompt_enabled,
            "ttt_seconds": row["ttt_seconds"],
            "score": row["score"],
            "submission_sha256": result["submission_sha256"],
        })

    report = {
        "schema": "nvarc-qwen2b-group2-lora-lr-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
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
