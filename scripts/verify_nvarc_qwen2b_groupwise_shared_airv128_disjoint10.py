#!/usr/bin/env python3
"""Verify the disjoint group-10 shared-ID AIRV128 confirmation."""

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


TASK_IDS = [
    "task_1", "task_2", "task_6", "task_9", "task_10",
    "task_11", "task_12", "task_13", "task_14", "task_16",
]
DEVELOPMENT_TASK_IDS = {
    "task_3", "task_4", "task_5", "task_7", "task_8",
    "task_15", "task_20", "task_24", "task_29", "task_30",
}
RECIPES = {
    "no_id_lora1e3_s64": ("none", 1e-3, 1e-2, 0, 64),
    "no_id_lora1e3_s128": ("none", 1e-3, 1e-2, 0, 128),
    "factorized_lora1e3_plr1e2_ps8": ("factorized", 1e-3, 1e-2, 8, 64),
    "factorized_lora5e4_plr1e2_ps8": ("factorized", 5e-4, 1e-2, 8, 64),
    "shared_lora5e4_plr1e2_ps8": ("shared", 5e-4, 1e-2, 8, 64),
    "shared_lora1e3_plr1e2_ps4": ("shared", 1e-3, 1e-2, 4, 64),
    "shared_lora1e3_plr1e2_ps8": ("shared", 1e-3, 1e-2, 8, 64),
    "shared_lora1e3_plr1e2_ps16": ("shared", 1e-3, 1e-2, 16, 64),
}
TRAIN_VIEWS = 4
DECODE_VIEWS = 128
GROUP_SIZE = 10
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def close(left: Any, right: float, label: str) -> None:
    if not math.isclose(float(left), right, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label}: {left} != {right}")


def select_shared(records: list[dict[str, Any]]) -> dict[str, Any]:
    shared = [row for row in records if row["mode"] == "shared"]
    if not shared:
        raise ValueError("missing shared-ID records")
    return min(
        shared,
        key=lambda row: (
            -int(row["score"]["exact_task_count"]),
            -float(row["score"]["macro_best_attempt_cell_accuracy"]),
            int(row["prompt_steps"]),
            float(row["ttt_seconds"]),
            row["arm"],
        ),
    )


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
    expected_recipes = {
        name: {
            "mode": mode,
            "lora_learning_rate": lora_lr,
            "prompt_learning_rate": prompt_lr,
            "prompt_steps": prompt_steps,
            "lora_steps": lora_steps,
        }
        for name, (mode, lora_lr, prompt_lr, prompt_steps, lora_steps) in RECIPES.items()
    }
    if (
        prereg.get("schema")
        != "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-preregistration-v1"
        or prereg.get("task_ids") != TASK_IDS
        or set(prereg.get("development_task_ids", [])) != DEVELOPMENT_TASK_IDS
        or prereg.get("recipes") != expected_recipes
        or prereg.get("task_group_size") != GROUP_SIZE
        or prereg.get("id_steps_per_group") != 64
        or prereg.get("no_id_steps_per_group") != [64, 128]
        or prereg.get("training_view_count") != TRAIN_VIEWS
        or prereg.get("decode_view_count") != DECODE_VIEWS
        or prereg.get("decode_batch_size") != 64
        or prereg.get("solutions_not_opened_or_hashed") is not True
    ):
        raise ValueError("groupwise AIRV128 preregistration drift")
    if set(TASK_IDS) & DEVELOPMENT_TASK_IDS:
        raise ValueError("development/confirmation panel overlap")

    repo = Path(prereg["repo"]).resolve()
    frozen_code = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt_decode_split.py",
        "groupwise_dependency_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo
        / "scripts/analyze_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.py",
        "verifier_sha256": Path(__file__).resolve(),
        "runner_sha256": repo / "scripts/run_local_nvarc_qwen2b_groupwise_shared_airv128_disjoint10.sh",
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
        task_id
        for task_id, task in challenges.items()
        if task_id not in DEVELOPMENT_TASK_IDS
        and len(task["train"]) == 4
        and len(task["test"]) == 1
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

    frozen: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    initial_loss: float | None = None
    for arm, (mode, lora_lr, prompt_lr, prompt_steps, lora_steps) in RECIPES.items():
        expected_usage = {
            str(view): {str(pair): lora_steps // 16 for pair in range(4)}
            for view in range(TRAIN_VIEWS)
        }
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        prompt_enabled = mode != "none"
        if (
            (arm_root / "FAILED").exists()
            or (arm_root / "score_receipt.json").exists()
            or "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
            or config != {key: result[key] for key in config}
        ):
            raise ValueError(f"failure, config drift, or label leak: {arm}")
        if (
            result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or set(submission) != set(TASK_IDS)
            or result.get("mode") != ("factorized" if mode == "none" else mode)
            or int(result.get("task_group_size", -1)) != GROUP_SIZE
            or int(result.get("physical_batch_size_full_group", -1)) != GROUP_SIZE
            or int(result.get("steps_per_group", -1)) != lora_steps
            or int(result.get("training_examples_per_task", -1)) != lora_steps
            or bool(result.get("prompt_enabled")) != prompt_enabled
            or int(result.get("training_view_count", -1)) != TRAIN_VIEWS
            or int(result.get("decode_view_count", -1)) != DECODE_VIEWS
            or len(result.get("views", [])) != DECODE_VIEWS
            or result.get("training_views") != result.get("views", [])[:TRAIN_VIEWS]
            or int(result.get("decode_batch_size", -1)) != 64
        ):
            raise ValueError(f"recipe drift: {arm}")
        close(result["lora_learning_rate"], lora_lr, f"LoRA LR {arm}")
        close(result["prompt_learning_rate"], prompt_lr, f"prompt LR {arm}")
        if int(result.get("prompt_steps", -1)) != prompt_steps:
            raise ValueError(f"prompt horizon drift: {arm}")

        groups = result.get("group_reports", [])
        if len(groups) != 1 or groups[0].get("task_ids") != TASK_IDS:
            raise ValueError(f"group partition drift: {arm}")
        group = groups[0]
        if (
            int(group.get("group_seed", -1)) != derive_group_seed(SEED, TASK_IDS)
            or int(group.get("optimizer_steps", -1)) != lora_steps
            or int(group.get("prompt_optimizer_steps", -1)) != prompt_steps
            or int(group.get("training_examples", -1)) != lora_steps * GROUP_SIZE
            or int(group.get("training_examples_per_task", -1)) != lora_steps
            or group.get("task_view_pair_example_counts")
            != {task_id: expected_usage for task_id in TASK_IDS}
        ):
            raise ValueError(f"compute or stream drift: {arm}")
        current_initial = float(group["initial_loss"])
        if initial_loss is not None and abs(current_initial - initial_loss) > 1e-6:
            raise ValueError(f"zero-initialization parity drift: {arm}")
        initial_loss = current_initial if initial_loss is None else initial_loss
        for metric in (
            "ttt_seconds", "decode_seconds", "ttt_peak_allocated_bytes",
            "decode_peak_allocated_bytes",
        ):
            value = float(group.get(metric, float("nan")))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid resource metric: {arm} {metric}")
        if any(
            int(task.get("requested_views", -1)) != DECODE_VIEWS
            for task in group.get("tasks", [])
        ):
            raise ValueError(f"decode-view accounting drift: {arm}")

        submission_path = arm_root / "submission.json"
        if result.get("submission_sha256") != digest(submission_path):
            raise ValueError(f"submission hash drift: {arm}")
        if max(
            (arm_root / name).stat().st_mtime_ns
            for name in ("config.json", "result.json", "submission.json", "COMPLETE")
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        hashes = analyzed[arm].get("hashes", {})
        if (
            hashes.get("config_sha256") != digest(arm_root / "config.json")
            or hashes.get("result_sha256") != digest(arm_root / "result.json")
            or hashes.get("submission_sha256") != digest(submission_path)
        ):
            raise ValueError(f"frozen analysis hash drift: {arm}")
        frozen[arm] = (result, submission, analyzed[arm])

    solutions_path = args.solutions.resolve()
    solutions_sha = digest(solutions_path)
    if (
        analysis.get("solutions") != str(solutions_path)
        or analysis.get("solutions_sha256") != solutions_sha
    ):
        raise ValueError("solutions receipt drift")
    solutions = load(solutions_path)
    records = []
    for arm, (mode, _lora_lr, _prompt_lr, prompt_steps, lora_steps) in RECIPES.items():
        result, submission, analyzed_row = frozen[arm]
        score = score_submission(submission, solutions, TASK_IDS)
        if analyzed_row.get("score") != score:
            raise ValueError(f"independent score mismatch: {arm}")
        group = result["group_reports"][0]
        records.append(
            {
                "arm": arm,
                "mode": mode,
                "lora_learning_rate": result["lora_learning_rate"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "prompt_steps": prompt_steps,
                "global_optimizer_updates": lora_steps,
                "training_examples": int(group["training_examples"]),
                "physical_batch_size": GROUP_SIZE,
                "ttt_seconds": float(group["ttt_seconds"]),
                "decode_seconds": float(group["decode_seconds"]),
                "peak_ttt_allocated_bytes": int(group["ttt_peak_allocated_bytes"]),
                "peak_decode_allocated_bytes": int(group["decode_peak_allocated_bytes"]),
                "score": score,
                "submission_sha256": result["submission_sha256"],
            }
        )

    report = {
        "schema": "nvarc-qwen2b-groupwise-shared-airv128-disjoint10-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
        "development_panel_disjoint": True,
        "task_group_size": GROUP_SIZE,
        "physical_batch_size": GROUP_SIZE,
        "training_view_count": TRAIN_VIEWS,
        "decode_view_count": DECODE_VIEWS,
        "decode_batch_size": 64,
        "best_shared_id": select_shared(records),
        "solutions_sha256": solutions_sha,
        "frontier_config_sha256": digest(prereg_path),
        "analysis_sha256": digest(analysis_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "records": records,
        "label_safety": (
            "all eight predictions completed without a solutions path before the "
            "frontier marker; labels were opened only by the analyzer and verifier"
        ),
    }
    atomic_json(root / "verification.json", report)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
