#!/usr/bin/env python3
"""Independently verify the matched NVARC Qwen groupwise-TTT frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from analyze_nvarc_task_id_batch_frontier import candidate_accuracy
from nvarc_qwen_groupwise_task_id_lora_ttt import (
    consecutive_groups,
    derive_group_seed,
)
from nvarc_qwen_task_aug_embedding_ttt import atomic_json, make_views


TASK_IDS = [
    "task_3",
    "task_4",
    "task_5",
    "task_7",
    "task_8",
    "task_15",
    "task_20",
    "task_24",
    "task_29",
    "task_30",
]
GROUP_SIZES = (1, 2, 5, 10)
SUPPORT_PAIRS = 4
STEPS = 64
VIEWS = 4
SEED = 42
LORA_LR = 5e-5
BASE_PROMPT_LR = 1e-3
PROMPT_STEPS = 8
LABEL_SAFETY = {
    "grouping_uses_labels": False,
    "predictions_finalized_before_external_scoring": True,
    "solutions_argument_supported": False,
    "test_outputs_read": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def expected_arms() -> dict[str, tuple[int, bool]]:
    arms = {}
    for group_size in GROUP_SIZES:
        batch_size = group_size * SUPPORT_PAIRS
        arms[f"no_id_g{group_size}_b{batch_size}"] = (group_size, False)
        arms[f"factorized_scaled_g{group_size}_b{batch_size}"] = (
            group_size,
            True,
        )
    return arms


def independent_score(
    submission: dict[str, Any], solutions: dict[str, Any]
) -> dict[str, Any]:
    exact_tasks = []
    query_scores = []
    per_task = {}
    valid_shape_attempts = 0
    for task_id in TASK_IDS:
        task_exact = True
        task_queries = []
        if len(submission[task_id]) != len(solutions[task_id]):
            raise ValueError(f"query-count drift: {task_id}")
        for query_index, target in enumerate(solutions[task_id]):
            attempt_scores = []
            for name in ("attempt_1", "attempt_2"):
                accuracy, shape_ok = candidate_accuracy(
                    submission[task_id][query_index].get(name), target
                )
                attempt_scores.append(float(accuracy))
                valid_shape_attempts += int(shape_ok)
            best = max(attempt_scores)
            task_exact = task_exact and best == 1.0
            query_scores.append(best)
            task_queries.append({"attempts": attempt_scores, "best": best})
        if task_exact:
            exact_tasks.append(task_id)
        per_task[task_id] = {"solved": task_exact, "queries": task_queries}
    return {
        "exact_tasks": exact_tasks,
        "exact_task_count": len(exact_tasks),
        "task_count": len(TASK_IDS),
        "macro_best_attempt_cell_accuracy": sum(query_scores) / len(query_scores),
        "valid_shape_attempts": valid_shape_attempts,
        "attempt_count": 2 * len(query_scores),
        "per_task": per_task,
    }


def assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label}: expected {expected}, got {actual}")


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
        != "nvarc-qwen2b-groupwise-frontier-preregistration-v1"
        or preregistration.get("task_ids") != TASK_IDS
        or preregistration.get("group_sizes") != list(GROUP_SIZES)
        or preregistration.get("solutions_not_opened_or_hashed") is not True
    ):
        raise ValueError("frontier preregistration drift")
    repo = Path(preregistration["repo"]).resolve()
    code_paths = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
        "runner_sha256": repo / "scripts/run_local_nvarc_qwen2b_groupwise_frontier.sh",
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
    expected_preregistered_recipe = {
        "support_pairs_per_task": SUPPORT_PAIRS,
        "steps_per_group": STEPS,
        "training_examples_per_task": STEPS * SUPPORT_PAIRS,
        "total_training_examples_per_arm": STEPS * SUPPORT_PAIRS * len(TASK_IDS),
        "task_update_contributions_per_arm": STEPS * len(TASK_IDS),
        "views": VIEWS,
        "prompt_optimizer_steps": PROMPT_STEPS,
        "decode_batch_size": 64,
        "seed": SEED,
    }
    if any(
        int(preregistration.get(key, -1)) != expected_value
        for key, expected_value in expected_preregistered_recipe.items()
    ):
        raise ValueError("preregistered compute recipe drift")
    assert_close(
        preregistration.get("lora_learning_rate"), LORA_LR, "preregistered LoRA LR"
    )
    assert_close(
        preregistration.get("base_prompt_learning_rate"),
        BASE_PROMPT_LR,
        "preregistered prompt LR",
    )

    expected = expected_arms()
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"frontier arm mismatch: {actual ^ set(expected)}")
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

    # Prediction artifacts and accounting are frozen before labels are read here.
    frozen: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    expected_views = json.loads(json.dumps(make_views(VIEWS, SEED)))
    reference: dict[str, Any] | None = None
    matched_keys = (
        "model",
        "challenge_sha256",
        "task_ids",
        "views",
        "virtual_tokens",
        "steps_per_group",
        "support_pairs_per_task",
        "training_examples_per_task",
        "lora_learning_rate",
        "lora_r",
        "lora_alpha",
        "decode_batch_size",
        "max_new_tokens",
        "seed",
        "injection",
    )
    initial_losses: dict[tuple[str, ...], float] = {}
    for arm, (group_size, prompt_enabled) in expected.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        if (arm_root / "FAILED").exists() or (arm_root / "score_receipt.json").exists():
            raise ValueError(f"failed or inline-scored prediction arm: {arm}")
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
            result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or set(submission) != set(TASK_IDS)
            or result.get("views") != expected_views
            or int(result.get("task_group_size", -1)) != group_size
            or int(result.get("physical_batch_size_full_group", -1))
            != group_size * SUPPORT_PAIRS
            or int(result.get("steps_per_group", -1)) != STEPS
            or int(result.get("support_pairs_per_task", -1)) != SUPPORT_PAIRS
            or int(result.get("training_examples_per_task", -1))
            != STEPS * SUPPORT_PAIRS
        ):
            raise ValueError(f"matched recipe or panel drift: {arm}")
        assert_close(result["lora_learning_rate"], LORA_LR, f"LoRA LR {arm}")
        if bool(result.get("prompt_enabled")) != prompt_enabled:
            raise ValueError(f"prompt identity drift: {arm}")
        if prompt_enabled:
            if result.get("mode") != "factorized":
                raise ValueError(f"ID mode drift: {arm}")
            assert_close(
                result["prompt_learning_rate"],
                BASE_PROMPT_LR * group_size,
                f"scaled prompt LR {arm}",
            )
            if int(result.get("prompt_steps", -1)) != PROMPT_STEPS:
                raise ValueError(f"prompt horizon drift: {arm}")
        elif int(result.get("prompt_steps", -1)) != 0:
            raise ValueError(f"disabled prompt received optimizer steps: {arm}")
        if reference is None:
            reference = result
        else:
            drift = [key for key in matched_keys if result.get(key) != reference.get(key)]
            if drift:
                raise ValueError(f"matched recipe drift in {arm}: {drift}")

        groups = result.get("group_reports", [])
        expected_groups = consecutive_groups(TASK_IDS, group_size)
        if [row.get("task_ids") for row in groups] != expected_groups:
            raise ValueError(f"deterministic group partition drift: {arm}")
        for group_index, (group, row) in enumerate(zip(expected_groups, groups, strict=True)):
            if (
                int(row.get("group_index", -1)) != group_index
                or int(row.get("group_seed", -1)) != derive_group_seed(SEED, group)
                or int(row.get("group_size", -1)) != len(group)
                or int(row.get("physical_batch_size", -1))
                != len(group) * SUPPORT_PAIRS
                or int(row.get("optimizer_steps", -1)) != STEPS
                or int(row.get("prompt_optimizer_steps", -1))
                != (PROMPT_STEPS if prompt_enabled else 0)
                or int(row.get("training_examples", -1))
                != STEPS * len(group) * SUPPORT_PAIRS
                or int(row.get("training_examples_per_task", -1))
                != STEPS * SUPPORT_PAIRS
            ):
                raise ValueError(f"group compute accounting drift: {arm} group {group_index}")
            if len(row.get("losses", [])) != STEPS or not all(
                math.isfinite(float(value)) for value in row["losses"]
            ):
                raise ValueError(f"loss trace drift: {arm} group {group_index}")
            for field in (
                "ttt_seconds",
                "decode_seconds",
                "ttt_peak_allocated_bytes",
                "decode_peak_allocated_bytes",
            ):
                value = float(row.get(field, float("nan")))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid resource metric: {arm} {group_index} {field}")
            if row.get("task_view_example_counts") != {
                task_id: {str(view): STEPS for view in range(VIEWS)}
                for task_id in group
            }:
                raise ValueError(f"task/view reuse drift: {arm} group {group_index}")
            task_rows = row.get("tasks", [])
            if [task.get("task_id") for task in task_rows] != group:
                raise ValueError(f"decode task coverage drift: {arm} group {group_index}")
            if any(
                int(task.get("requested_views", -1)) != VIEWS
                or len(task.get("decode_tokens_sha256", "")) != 64
                for task in task_rows
            ):
                raise ValueError(f"decode receipt drift: {arm} group {group_index}")
            group_key = tuple(group)
            initial_loss = float(row["initial_loss"])
            if group_key in initial_losses and abs(initial_loss - initial_losses[group_key]) > 1e-6:
                raise ValueError(f"zero-init initial-loss drift: {arm} group {group_index}")
            initial_losses.setdefault(group_key, initial_loss)

        total_updates = sum(int(row["optimizer_steps"]) for row in groups)
        total_examples = sum(int(row["training_examples"]) for row in groups)
        task_contributions = sum(
            int(row["optimizer_steps"]) * len(row["task_ids"]) for row in groups
        )
        if (
            total_updates != STEPS * len(TASK_IDS) // group_size
            or total_examples != STEPS * SUPPORT_PAIRS * len(TASK_IDS)
            or task_contributions != STEPS * len(TASK_IDS)
        ):
            raise ValueError(f"frontier-level compute mismatch: {arm}")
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
            or int(analyzed_row.get("task_update_contributions", -1))
            != task_contributions
            or int(analyzed_row.get("training_examples", -1)) != total_examples
        ):
            raise ValueError(f"post-frontier frozen receipt drift: {arm}")
        frozen[arm] = (result, submission, analyzed_row)

    # This is intentionally the first solutions read in this verifier process.
    solutions_path = args.solutions.resolve()
    if analysis_path.stat().st_mtime_ns < marker.stat().st_mtime_ns:
        raise ValueError("analysis predates frontier completion marker")
    if analysis.get("solutions") != str(solutions_path):
        raise ValueError("analysis solutions path drift")
    solutions_sha256 = digest(solutions_path)
    if analysis.get("solutions_sha256") != solutions_sha256:
        raise ValueError("analysis solutions hash drift")
    solutions = load(solutions_path)
    records = []
    for arm in expected:
        result, submission, analyzed_row = frozen[arm]
        score = independent_score(submission, solutions)
        analyzed_score = analyzed_row.get("score", {})
        for key in (
            "exact_tasks",
            "exact_task_count",
            "task_count",
            "valid_shape_attempts",
            "attempt_count",
            "per_task",
        ):
            if score[key] != analyzed_score.get(key):
                raise ValueError(f"independent score mismatch: {arm} {key}")
        assert_close(
            score["macro_best_attempt_cell_accuracy"],
            analyzed_score.get("macro_best_attempt_cell_accuracy"),
            f"independent macro score {arm}",
        )
        records.append(
            {
                "arm": arm,
                "task_group_size": result["task_group_size"],
                "prompt_enabled": result["prompt_enabled"],
                "global_optimizer_updates": analyzed_row["global_optimizer_updates"],
                "task_update_contributions": analyzed_row["task_update_contributions"],
                "training_examples": analyzed_row["training_examples"],
                "ttt_seconds": analyzed_row["ttt_seconds"],
                "ttt_speedup_vs_group1": analyzed_row["ttt_speedup_vs_group1"],
                "score": score,
                "submission_sha256": result["submission_sha256"],
            }
        )

    report = {
        "schema": "nvarc-qwen2b-groupwise-frontier-verification-v1",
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
