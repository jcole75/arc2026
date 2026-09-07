#!/usr/bin/env python3
"""Verify the second disjoint confirmation of selected group-10 horizons."""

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
    "task_17", "task_18", "task_19", "task_21", "task_22",
    "task_23", "task_25", "task_26", "task_27", "task_28",
]
EXCLUDED_TASK_IDS = {
    "task_1", "task_2", "task_3", "task_4", "task_5", "task_6", "task_7", "task_8",
    "task_9", "task_10", "task_11", "task_12", "task_13", "task_14", "task_15",
    "task_16", "task_20", "task_24", "task_29", "task_30",
}
ARMS = ("selected_no_id", "selected_factorized")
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
        prereg.get("schema") != "nvarc-qwen2b-group10-horizon-confirmation-preregistration-v1"
        or prereg.get("task_ids") != TASK_IDS
        or set(prereg.get("excluded_task_ids", [])) != EXCLUDED_TASK_IDS
        or set(recipes) != set(ARMS)
        or prereg.get("solutions_not_opened_or_hashed") is not True
    ):
        raise ValueError("confirmation preregistration drift")

    repo = Path(prereg["repo"]).resolve()
    frozen_code = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py",
        "groupwise_dependency_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
        "runner_sha256": repo / "scripts/run_local_nvarc_qwen2b_group10_horizon_confirmation.sh",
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
        if task_id not in EXCLUDED_TASK_IDS
        and len(task["train"]) == 4 and len(task["test"]) == 1
        and all("output" not in query for query in task["test"])
    ]
    eligible.sort(key=lambda value: int(re.fullmatch(r"task_(\d+)", value).group(1)))
    if eligible[:10] != TASK_IDS:
        raise ValueError("challenge-only confirmation panel selection drift")

    selection_path = Path(prereg["selection_source"]).resolve()
    if digest(selection_path) != prereg.get("selection_source_sha256"):
        raise ValueError("development selection receipt hash drift")
    selection = load(selection_path)
    if selection.get("status") != "verified_complete":
        raise ValueError("development horizon source is not verified")
    selected_records = {row["arm"]: row for row in selection.get("records", [])}
    source_best = selection.get("family_best", {})
    expected_recipes = {}
    for arm, family in (("selected_no_id", "no_id"), ("selected_factorized", "factorized")):
        source = selected_records[source_best[family]]
        prompt_enabled = family == "factorized"
        expected_recipes[arm] = {
            "task_group_size": 10,
            "total_steps": source["total_steps"],
            "lora_learning_rate": source["lora_learning_rate"],
            "prompt_enabled": prompt_enabled,
            "prompt_learning_rate": 1e-2,
            "prompt_steps": source["prompt_steps"] if prompt_enabled else 0,
        }
    if recipes != expected_recipes:
        raise ValueError("development-selected recipe drift")

    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(ARMS):
        raise ValueError(f"arm mismatch: {actual ^ set(ARMS)}")
    analysis = load(analysis_path)
    analyzed = {row["arm"]: row for row in analysis.get("records", [])}
    if (
        analysis.get("status") != "complete"
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        or analysis.get("task_ids") != TASK_IDS
        or set(analyzed) != set(ARMS)
        or analysis_path.stat().st_mtime_ns < marker.stat().st_mtime_ns
    ):
        raise ValueError("post-frontier analysis drift")

    frozen = {}
    for arm in ARMS:
        recipe = recipes[arm]
        steps = int(recipe["total_steps"])
        prompt_enabled = bool(recipe["prompt_enabled"])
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
            or int(result.get("task_group_size", -1)) != 10
            or int(result.get("physical_batch_size_full_group", -1)) != 10
            or int(result.get("steps_per_group", -1)) != steps
            or int(result.get("training_examples_per_task", -1)) != steps
            or bool(result.get("prompt_enabled")) != prompt_enabled
            or int(result.get("prompt_steps", -1)) != int(recipe["prompt_steps"])
        ):
            raise ValueError(f"selected recipe drift: {arm}")
        close(result["lora_learning_rate"], recipe["lora_learning_rate"], f"LoRA LR {arm}")
        close(result["prompt_learning_rate"], 1e-2, f"prompt LR {arm}")
        groups = result.get("group_reports", [])
        if len(groups) != 1 or groups[0].get("task_ids") != TASK_IDS:
            raise ValueError(f"partition drift: {arm}")
        row = groups[0]
        if (
            int(row.get("group_seed", -1)) != derive_group_seed(SEED, TASK_IDS)
            or int(row.get("optimizer_steps", -1)) != steps
            or int(row.get("prompt_optimizer_steps", -1)) != int(recipe["prompt_steps"])
            or int(row.get("training_examples", -1)) != steps * len(TASK_IDS)
            or row.get("task_view_pair_example_counts")
            != {task_id: usage_for_steps(steps) for task_id in TASK_IDS}
        ):
            raise ValueError(f"compute/stream drift: {arm}")
        submission_path = arm_root / "submission.json"
        if result.get("submission_sha256") != digest(submission_path):
            raise ValueError(f"submission hash drift: {arm}")
        artifact_names = ("config.json", "result.json", "submission.json", "COMPLETE")
        if max(
            (arm_root / name).stat().st_mtime_ns for name in artifact_names
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        hashes = analyzed[arm].get("hashes", {})
        if (
            hashes.get("config_sha256") != digest(arm_root / "config.json")
            or hashes.get("result_sha256") != digest(arm_root / "result.json")
            or hashes.get("submission_sha256") != digest(submission_path)
        ):
            raise ValueError(f"frozen analysis hash drift: {arm}")
        frozen[arm] = (result, submission)

    solutions_path = args.solutions.resolve()
    solutions_sha = digest(solutions_path)
    if analysis.get("solutions") != str(solutions_path) or analysis.get("solutions_sha256") != solutions_sha:
        raise ValueError("solutions receipt drift")
    solutions = load(solutions_path)
    records = []
    for arm in ARMS:
        result, submission = frozen[arm]
        score = score_submission(submission, solutions, TASK_IDS)
        if analyzed[arm].get("score") != score:
            raise ValueError(f"independent score mismatch: {arm}")
        row = result["group_reports"][0]
        records.append({
            "arm": arm,
            "prompt_enabled": result["prompt_enabled"],
            "total_steps": result["steps_per_group"],
            "prompt_steps": result["prompt_steps"],
            "lora_learning_rate": result["lora_learning_rate"],
            "ttt_seconds": row["ttt_seconds"],
            "peak_ttt_allocated_bytes": row["ttt_peak_allocated_bytes"],
            "score": score,
            "submission_sha256": result["submission_sha256"],
        })
    report = {
        "schema": "nvarc-qwen2b-group10-horizon-confirmation-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
        "prior_panels_disjoint": True,
        "selection_source_sha256": digest(selection_path),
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
