#!/usr/bin/env python3
"""Verify the fresh tasks31-40 selected no-ID/shared-ID AIRV128 comparison."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission
from nvarc_qwen_groupwise_task_id_lora_ttt import derive_group_seed
from nvarc_qwen_task_aug_embedding_ttt import atomic_json
from verify_nvarc_qwen2b_groupwise_frontier import LABEL_SAFETY, digest, load


TASK_IDS = [f"task_{index}" for index in range(31, 41)]
EXCLUDED_TASK_IDS = {f"task_{index}" for index in range(1, 31)}
ARMS = ("selected_no_id", "selected_shared")
TRAIN_VIEWS = 4
DECODE_VIEWS = 128
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def close(left: Any, right: float, label: str) -> None:
    if not math.isclose(float(left), right, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label}: {left} != {right}")


def select_no_id(records: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in records if row["mode"] == "none"]
    if not rows:
        raise ValueError("missing no-ID records")
    return min(
        rows,
        key=lambda row: (
            -int(row["score"]["exact_task_count"]),
            -float(row["score"]["macro_best_attempt_cell_accuracy"]),
            int(row["global_optimizer_updates"]),
            float(row["ttt_seconds"]),
            row["arm"],
        ),
    )


def competitive(shared: dict[str, Any], no_id: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
    shared_score = shared["score"]
    no_id_score = no_id["score"]
    quality_match = (
        int(shared_score["exact_task_count"]) >= int(no_id_score["exact_task_count"])
        and float(shared_score["macro_best_attempt_cell_accuracy"])
        >= float(no_id_score["macro_best_attempt_cell_accuracy"]) - 0.01
    )
    efficient_near_match = (
        int(shared_score["exact_task_count"]) >= int(no_id_score["exact_task_count"]) - 1
        and float(shared_score["macro_best_attempt_cell_accuracy"])
        >= float(no_id_score["macro_best_attempt_cell_accuracy"]) - 0.02
        and float(shared["ttt_seconds"]) <= 0.75 * float(no_id["ttt_seconds"])
    )
    return quality_match or efficient_near_match, {
        "quality_match": quality_match,
        "efficient_near_match": efficient_near_match,
    }


def usage_for_steps(steps: int) -> dict[str, dict[str, int]]:
    usage: dict[str, dict[str, int]] = {}
    for update in range(steps):
        view, pair = divmod(update % 16, 4)
        bucket = usage.setdefault(str(view), {})
        bucket[str(pair)] = bucket.get(str(pair), 0) + 1
    return usage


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
    recipes = prereg.get("selected_recipes", {})
    if (
        prereg.get("schema")
        != "nvarc-qwen2b-groupwise-shared-airv128-fresh10-preregistration-v1"
        or prereg.get("task_ids") != TASK_IDS
        or set(prereg.get("excluded_task_ids", [])) != EXCLUDED_TASK_IDS
        or set(recipes) != set(ARMS)
        or prereg.get("competitive") is not True
        or prereg.get("solutions_not_opened_or_hashed") is not True
        or prereg.get("label_safety")
        != {
            "evaluator_accepts_solutions": False,
            "evaluator_environment_solution_variables_unset": True,
            "predictions_finalize_before_solution_file_is_opened": True,
            "scoring_is_host_side_after_frontier_marker": True,
            "fresh_task_ids_created_locally": True,
        }
    ):
        raise ValueError("fresh10 preregistration drift")

    repo = Path(prereg["repo"]).resolve()
    frozen_code = {
        "evaluator_sha256": repo
        / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "groupwise_dependency_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo
        / "scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_fresh10.py",
        "verifier_sha256": Path(__file__).resolve(),
        "runner_sha256": repo
        / "scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_fresh10.sh",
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
            raise ValueError(f"frozen input mismatch: {key}")
    model_config = load(model_path / "config.json")
    hidden_size = int(model_config.get("hidden_size", 0))
    if hidden_size < 1:
        raise ValueError("model hidden size missing")

    challenges = load(challenge_path)
    eligible = [
        task_id
        for task_id, task in challenges.items()
        if task_id not in EXCLUDED_TASK_IDS
        and len(task["train"]) == 4
        and len(task["test"]) == 1
        and all("output" not in query for query in task["test"])
    ]
    eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
    if eligible[:10] != TASK_IDS:
        raise ValueError("fresh10 challenge-only selection drift")

    selection_path = Path(prereg["selection_source"]).resolve()
    if digest(selection_path) != prereg.get("selection_source_sha256"):
        raise ValueError("selection-source hash drift")
    selection = load(selection_path)
    records = selection.get("records", [])
    best_no_id = select_no_id(records)
    best_shared = selection.get("best_shared_id")
    passed, reasons = competitive(best_shared, best_no_id)
    if (
        selection.get("schema")
        != "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-verification-v1"
        or selection.get("status") != "verified_complete"
        or not passed
        or prereg.get("competitive_reasons") != reasons
        or prereg.get("selection_records")
        != {"selected_no_id": best_no_id, "selected_shared": best_shared}
    ):
        raise ValueError("selection or competitiveness drift")

    expected_recipes = {
        "selected_no_id": {
            "mode": "none",
            "total_steps": int(best_no_id["global_optimizer_updates"]),
            "lora_learning_rate": float(best_no_id["lora_learning_rate"]),
            "prompt_learning_rate": float(best_no_id["prompt_learning_rate"]),
            "prompt_steps": 0,
        },
        "selected_shared": {
            "mode": "shared",
            "total_steps": int(best_shared["global_optimizer_updates"]),
            "lora_learning_rate": float(best_shared["lora_learning_rate"]),
            "prompt_learning_rate": float(best_shared["prompt_learning_rate"]),
            "prompt_steps": int(best_shared["prompt_steps"]),
        },
    }
    if recipes != expected_recipes:
        raise ValueError("selected recipe drift")

    analysis = load(analysis_path)
    analyzed = {row["arm"]: row for row in analysis.get("records", [])}
    if (
        analysis.get("schema")
        != "nvarc-qwen2b-groupwise-shared-airv128-fresh10-analysis-v1"
        or analysis.get("status") != "complete"
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        or analysis.get("task_ids") != TASK_IDS
        or set(analyzed) != set(ARMS)
        or analysis_path.stat().st_mtime_ns < marker.stat().st_mtime_ns
    ):
        raise ValueError("post-frontier analysis drift")

    initial_loss: float | None = None
    frozen: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for arm in ARMS:
        recipe = recipes[arm]
        steps = int(recipe["total_steps"])
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        expected_mode = "factorized" if arm == "selected_no_id" else "shared"
        expected_prompt = arm == "selected_shared"
        if (
            (arm_root / "FAILED").exists()
            or "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
            or config != {key: result[key] for key in config}
            or result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or set(submission) != set(TASK_IDS)
            or result.get("mode") != expected_mode
            or bool(result.get("prompt_enabled")) != expected_prompt
            or int(result.get("steps_per_group", -1)) != steps
            or int(result.get("training_examples_per_task", -1)) != steps
            or int(result.get("prompt_steps", -1)) != int(recipe["prompt_steps"])
            or int(result.get("task_group_size", -1)) != 10
            or int(result.get("physical_batch_size_full_group", -1)) != 10
            or int(result.get("training_view_count", -1)) != TRAIN_VIEWS
            or int(result.get("decode_view_count", -1)) != DECODE_VIEWS
            or int(result.get("decode_batch_size", -1)) != 64
            or len(result.get("views", [])) != DECODE_VIEWS
            or result.get("training_views") != result.get("views", [])[:TRAIN_VIEWS]
            or result.get("injection") != "additive"
            or result.get("prompt_contract")
            != "fresh soft task+task/view ID; visible input board only"
        ):
            raise ValueError(f"prediction recipe or safety drift: {arm}")
        close(result["lora_learning_rate"], recipe["lora_learning_rate"], f"LoRA LR {arm}")
        close(result["prompt_learning_rate"], recipe["prompt_learning_rate"], f"ID LR {arm}")
        group = result["group_reports"][0]
        if (
            group.get("task_ids") != TASK_IDS
            or int(group.get("group_seed", -1)) != derive_group_seed(SEED, TASK_IDS)
            or int(group.get("optimizer_steps", -1)) != steps
            or int(group.get("prompt_optimizer_steps", -1)) != int(recipe["prompt_steps"])
            or int(group.get("training_examples", -1)) != steps * 10
            or group.get("task_view_pair_example_counts")
            != {task_id: usage_for_steps(steps) for task_id in TASK_IDS}
            or len(group.get("tasks", [])) != len(TASK_IDS)
            or any(
                int(task.get("requested_views", -1)) != DECODE_VIEWS
                for task in group.get("tasks", [])
            )
        ):
            raise ValueError(f"stream or compute drift: {arm}")
        prompt_parameters = int(result.get("prompt_trainable_parameters", -1))
        expected_prompt_parameters = 10 * 4 * hidden_size if expected_prompt else 0
        if prompt_parameters != expected_prompt_parameters:
            raise ValueError(f"task-ID trainable-parameter drift: {arm}")
        current_initial = float(group["initial_loss"])
        if initial_loss is not None and abs(current_initial - initial_loss) > 1e-6:
            raise ValueError(f"zero-initialization parity drift: {arm}")
        initial_loss = current_initial if initial_loss is None else initial_loss
        for metric in (
            "ttt_seconds",
            "decode_seconds",
            "ttt_peak_allocated_bytes",
            "decode_peak_allocated_bytes",
        ):
            value = float(group.get(metric, float("nan")))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid runtime metric: {arm} {metric}")
        submission_path = arm_root / "submission.json"
        if result.get("submission_sha256") != digest(submission_path):
            raise ValueError(f"submission hash drift: {arm}")
        if max(
            (arm_root / name).stat().st_mtime_ns
            for name in ("config.json", "result.json", "submission.json", "COMPLETE")
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        hashes = analyzed[arm]["hashes"]
        if (
            hashes["config_sha256"] != digest(arm_root / "config.json")
            or hashes["result_sha256"] != digest(arm_root / "result.json")
            or hashes["submission_sha256"] != digest(submission_path)
        ):
            raise ValueError(f"analysis hash drift: {arm}")
        frozen[arm] = result, submission

    solutions_path = args.solutions.resolve()
    solutions = load(solutions_path)
    verified_records = []
    for arm in ARMS:
        result, submission = frozen[arm]
        score = score_submission(submission, solutions, TASK_IDS)
        if analyzed[arm]["score"] != score:
            raise ValueError(f"independent score mismatch: {arm}")
        group = result["group_reports"][0]
        verified_records.append(
            {
                "arm": arm,
                "mode": recipes[arm]["mode"],
                "total_steps": result["steps_per_group"],
                "prompt_steps": result["prompt_steps"],
                "lora_learning_rate": result["lora_learning_rate"],
                "ttt_seconds": group["ttt_seconds"],
                "decode_seconds": group["decode_seconds"],
                "peak_ttt_allocated_bytes": group["ttt_peak_allocated_bytes"],
                "score": score,
                "submission_sha256": result["submission_sha256"],
            }
        )
    report = {
        "schema": "nvarc-qwen2b-groupwise-shared-airv128-fresh10-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
        "prior_panels_disjoint": True,
        "fresh_task_ids_created_locally": True,
        "selection_source_sha256": digest(selection_path),
        "solutions_sha256": digest(solutions_path),
        "frontier_config_sha256": digest(prereg_path),
        "analysis_sha256": digest(analysis_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "records": verified_records,
        "label_safety": (
            "both tasks31-40 predictions finalized with fresh zero-initialized local IDs "
            "before the host-side analyzer opened labels"
        ),
    }
    atomic_json(root / "verification.json", report)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
