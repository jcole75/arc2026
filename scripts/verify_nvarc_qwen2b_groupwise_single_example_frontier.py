#!/usr/bin/env python3
"""Verify the batch-1-matched, one-example-per-task groupwise TTT frontier."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from nvarc_qwen_groupwise_task_id_lora_ttt import (
    consecutive_groups,
    derive_group_seed,
)
from nvarc_qwen_task_aug_embedding_ttt import atomic_json, make_views
from verify_nvarc_qwen2b_groupwise_frontier import (
    BASE_PROMPT_LR,
    LABEL_SAFETY,
    LORA_LR,
    PROMPT_STEPS,
    SEED,
    TASK_IDS,
    VIEWS,
    assert_close,
    digest,
    independent_score,
    load,
)


STEPS = 64
SUPPORT_PAIRS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def expected_arms() -> dict[str, tuple[int, bool, float | None, str]]:
    arms = {}
    for group_size in (1, 2, 5, 10):
        arms[f"no_id_g{group_size}_b{group_size}"] = (
            group_size,
            False,
            None,
            "none",
        )
        arms[f"factorized_unscaled_g{group_size}_b{group_size}"] = (
            group_size,
            True,
            BASE_PROMPT_LR,
            "unscaled",
        )
        if group_size > 1:
            arms[f"factorized_scaled_g{group_size}_b{group_size}"] = (
                group_size,
                True,
                BASE_PROMPT_LR * group_size,
                "linear",
            )
    return arms


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    root = args.root.resolve()
    marker = root / "FRONTIER_COMPLETE"
    analysis_path = root / "analysis.json"
    preregistration_path = root / "frontier_config.json"
    for path in (marker, analysis_path, preregistration_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    preregistration = load(preregistration_path)
    if (
        preregistration.get("schema")
        != "nvarc-qwen2b-groupwise-single-example-preregistration-v1"
        or preregistration.get("task_ids") != TASK_IDS
        or preregistration.get("group_sizes") != [1, 2, 5, 10]
        or preregistration.get("solutions_not_opened_or_hashed") is not True
        or preregistration.get("id_lr_policies") != ["unscaled", "linear"]
    ):
        raise ValueError("single-example frontier preregistration drift")
    repo = Path(preregistration["repo"]).resolve()
    code_paths = {
        "evaluator_sha256": repo
        / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py",
        "groupwise_dependency_sha256": repo
        / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
        "shared_verifier_dependency_sha256": repo
        / "scripts/verify_nvarc_qwen2b_groupwise_frontier.py",
        "runner_sha256": repo
        / "scripts/run_local_nvarc_qwen2b_groupwise_single_example_frontier.sh",
    }
    for key, path in code_paths.items():
        if preregistration.get(key) != digest(path):
            raise ValueError(f"frozen implementation hash mismatch: {key}")
    challenge_path = Path(preregistration["challenges"]).resolve()
    model_path = Path(preregistration["model"]).resolve()
    for key, path in (
        ("challenge_sha256", challenge_path),
        ("model_config_sha256", model_path / "config.json"),
        ("model_weights_sha256", model_path / "model.safetensors"),
    ):
        if preregistration.get(key) != digest(path):
            raise ValueError(f"frozen input hash mismatch: {key}")
    expected_recipe = {
        "support_pairs_per_task": SUPPORT_PAIRS,
        "examples_per_task_per_update": 1,
        "steps_per_group": STEPS,
        "training_examples_per_task": STEPS,
        "total_training_examples_per_arm": STEPS * len(TASK_IDS),
        "task_update_contributions_per_arm": STEPS * len(TASK_IDS),
        "views": VIEWS,
        "prompt_optimizer_steps": PROMPT_STEPS,
        "decode_batch_size": 64,
        "seed": SEED,
    }
    if any(
        int(preregistration.get(key, -1)) != expected_value
        for key, expected_value in expected_recipe.items()
    ):
        raise ValueError("preregistered compute recipe drift")
    assert_close(preregistration["lora_learning_rate"], LORA_LR, "LoRA LR")
    assert_close(
        preregistration["base_prompt_learning_rate"],
        BASE_PROMPT_LR,
        "base prompt LR",
    )

    expected = expected_arms()
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"single-example arm mismatch: {actual ^ set(expected)}")
    analysis = load(analysis_path)
    if (
        analysis.get("schema") != "nvarc-qwen2b-groupwise-frontier-analysis-v1"
        or analysis.get("status") != "complete"
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        or analysis.get("task_ids") != TASK_IDS
    ):
        raise ValueError("post-frontier analysis receipt drift")
    analyzed = {row["arm"]: row for row in analysis.get("records", [])}
    if set(analyzed) != set(expected):
        raise ValueError("analysis arm coverage drift")

    frozen: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    expected_views = json.loads(json.dumps(make_views(VIEWS, SEED)))
    matched_keys = (
        "model",
        "challenge_sha256",
        "task_ids",
        "views",
        "virtual_tokens",
        "steps_per_group",
        "support_pairs_per_task",
        "examples_per_task_per_update",
        "training_examples_per_task",
        "lora_learning_rate",
        "lora_r",
        "lora_alpha",
        "decode_batch_size",
        "max_new_tokens",
        "seed",
        "injection",
    )
    reference: dict[str, Any] | None = None
    initial_losses: dict[tuple[str, ...], float] = {}
    expected_usage = {
        str(view): {str(pair): 4 for pair in range(SUPPORT_PAIRS)}
        for view in range(VIEWS)
    }
    for arm, (group_size, prompt_enabled, prompt_lr, _lr_policy) in expected.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        if (arm_root / "FAILED").exists() or (arm_root / "score_receipt.json").exists():
            raise ValueError(f"failed or inline-scored arm: {arm}")
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered prediction config: {arm}")
        if result.get("score") is not None or result.get("score_receipt") is not None:
            raise ValueError(f"labels entered prediction result: {arm}")
        if config != {key: result[key] for key in config}:
            raise ValueError(f"config/result receipt drift: {arm}")
        if config.get("label_safety") != LABEL_SAFETY:
            raise ValueError(f"label-safety contract drift: {arm}")
        if (
            result.get("schema")
            != "nvarc-qwen2b-groupwise-single-example-task-id-ttt-v1"
            or result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or set(submission) != set(TASK_IDS)
            or result.get("views") != expected_views
            or int(result.get("task_group_size", -1)) != group_size
            or int(result.get("physical_batch_size_full_group", -1)) != group_size
            or int(result.get("steps_per_group", -1)) != STEPS
            or int(result.get("support_pairs_per_task", -1)) != SUPPORT_PAIRS
            or int(result.get("training_examples_per_task", -1)) != STEPS
            or int(result.get("examples_per_task_per_update", -1)) != 1
        ):
            raise ValueError(f"matched recipe or panel drift: {arm}")
        if bool(result.get("prompt_enabled")) != prompt_enabled:
            raise ValueError(f"prompt identity drift: {arm}")
        assert_close(result["lora_learning_rate"], LORA_LR, f"LoRA LR {arm}")
        if prompt_enabled:
            if result.get("mode") != "factorized" or int(result["prompt_steps"]) != PROMPT_STEPS:
                raise ValueError(f"ID recipe drift: {arm}")
            assert_close(result["prompt_learning_rate"], prompt_lr, f"prompt LR {arm}")
        elif int(result.get("prompt_steps", -1)) != 0:
            raise ValueError(f"disabled prompt received updates: {arm}")
        if reference is None:
            reference = result
        else:
            drift = [key for key in matched_keys if result.get(key) != reference.get(key)]
            if drift:
                raise ValueError(f"matched recipe drift in {arm}: {drift}")

        groups = result.get("group_reports", [])
        expected_groups = consecutive_groups(TASK_IDS, group_size)
        if [row.get("task_ids") for row in groups] != expected_groups:
            raise ValueError(f"group partition drift: {arm}")
        for group_index, (group, row) in enumerate(zip(expected_groups, groups, strict=True)):
            if (
                int(row.get("group_index", -1)) != group_index
                or int(row.get("group_seed", -1)) != derive_group_seed(SEED, group)
                or int(row.get("physical_batch_size", -1)) != len(group)
                or int(row.get("optimizer_steps", -1)) != STEPS
                or int(row.get("prompt_optimizer_steps", -1))
                != (PROMPT_STEPS if prompt_enabled else 0)
                or int(row.get("training_examples", -1)) != STEPS * len(group)
                or int(row.get("training_examples_per_task", -1)) != STEPS
            ):
                raise ValueError(f"group compute accounting drift: {arm} {group_index}")
            if len(row.get("losses", [])) != STEPS or not all(
                math.isfinite(float(value)) for value in row["losses"]
            ):
                raise ValueError(f"loss trace drift: {arm} {group_index}")
            if row.get("task_view_pair_example_counts") != {
                task_id: expected_usage for task_id in group
            }:
                raise ValueError(f"pair/view stream drift: {arm} {group_index}")
            group_key = tuple(group)
            initial_loss = float(row["initial_loss"])
            if group_key in initial_losses and abs(initial_loss - initial_losses[group_key]) > 1e-6:
                raise ValueError(f"zero-init initial-loss drift: {arm} {group_index}")
            initial_losses.setdefault(group_key, initial_loss)
            if [task.get("task_id") for task in row.get("tasks", [])] != group:
                raise ValueError(f"decode task coverage drift: {arm} {group_index}")
        total_updates = sum(int(row["optimizer_steps"]) for row in groups)
        total_examples = sum(int(row["training_examples"]) for row in groups)
        task_contributions = sum(
            int(row["optimizer_steps"]) * len(row["task_ids"]) for row in groups
        )
        if (
            total_updates != STEPS * len(TASK_IDS) // group_size
            or total_examples != STEPS * len(TASK_IDS)
            or task_contributions != STEPS * len(TASK_IDS)
        ):
            raise ValueError(f"frontier compute mismatch: {arm}")
        submission_path = arm_root / "submission.json"
        if result.get("submission_sha256") != digest(submission_path):
            raise ValueError(f"submission hash mismatch: {arm}")
        if max(
            (arm_root / name).stat().st_mtime_ns
            for name in ("config.json", "result.json", "submission.json", "COMPLETE")
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        analyzed_row = analyzed[arm]
        hashes = analyzed_row.get("hashes", {})
        if (
            hashes.get("config_sha256") != digest(arm_root / "config.json")
            or hashes.get("result_sha256") != digest(arm_root / "result.json")
            or hashes.get("submission_sha256") != digest(submission_path)
            or int(analyzed_row.get("global_optimizer_updates", -1)) != total_updates
            or int(analyzed_row.get("training_examples", -1)) != total_examples
        ):
            raise ValueError(f"analysis receipt drift: {arm}")
        frozen[arm] = (result, submission, analyzed_row)

    if analysis_path.stat().st_mtime_ns < marker.stat().st_mtime_ns:
        raise ValueError("analysis predates frontier marker")
    solutions_path = args.solutions.resolve()
    if analysis.get("solutions") != str(solutions_path):
        raise ValueError("analysis solutions path drift")
    solutions_sha256 = digest(solutions_path)
    if analysis.get("solutions_sha256") != solutions_sha256:
        raise ValueError("analysis solutions hash drift")
    solutions = load(solutions_path)
    records = []
    for arm, (_group_size, _enabled, _lr, lr_policy) in expected.items():
        result, submission, analyzed_row = frozen[arm]
        score = independent_score(submission, solutions)
        analyzed_score = analyzed_row.get("score", {})
        if score != analyzed_score:
            raise ValueError(f"independent score mismatch: {arm}")
        records.append(
            {
                "arm": arm,
                "id_lr_policy": lr_policy,
                "task_group_size": result["task_group_size"],
                "prompt_enabled": result["prompt_enabled"],
                "global_optimizer_updates": analyzed_row["global_optimizer_updates"],
                "training_examples": analyzed_row["training_examples"],
                "ttt_seconds": analyzed_row["ttt_seconds"],
                "ttt_speedup_vs_group1": analyzed_row["ttt_speedup_vs_group1"],
                "score": score,
                "submission_sha256": result["submission_sha256"],
            }
        )
    report = {
        "schema": "nvarc-qwen2b-groupwise-single-example-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
        "solutions_sha256": solutions_sha256,
        "frontier_config_sha256": digest(preregistration_path),
        "analysis_sha256": digest(analysis_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "matched_recipe_keys": list(matched_keys),
        "records": records,
    }
    atomic_json(root / "verification.json", report)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
