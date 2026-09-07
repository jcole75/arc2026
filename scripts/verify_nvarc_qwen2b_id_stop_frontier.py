#!/usr/bin/env python3
"""Independently verify the task-ID-only stopping frontier and its selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verify_nvarc_qwen2b_taskid_long_continue import atomic_json, digest, independent_score, load


TASK_IDS = ["task_5", "task_7", "task_20", "task_24", "task_30"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def expected_arms() -> dict[str, tuple[str, float, int]]:
    arms = {"no_id_s64": ("factorized", 1e-4, 0)}
    for prompt_steps in (8, 16, 32, 64):
        arms[f"shared_plr1e4_ps{prompt_steps}"] = ("shared", 1e-4, prompt_steps)
        arms[f"factorized_plr1e4_ps{prompt_steps}"] = ("factorized", 1e-4, prompt_steps)
    for prompt_steps in (4, 8, 16, 32):
        arms[f"factorized_plr1e3_ps{prompt_steps}"] = ("factorized", 1e-3, prompt_steps)
    return arms


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    root = args.root.resolve()
    for name in ("FRONTIER_COMPLETE", "analysis.json", "selection.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    expected = expected_arms()
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"ID-stop arm mismatch: {actual ^ set(expected)}")
    # Freeze every prediction and receipt before labels are opened here.
    for arm in expected:
        for name in ("COMPLETE", "result.json", "config.json", "submission.json", "score_receipt.json"):
            if not (root / arm / name).is_file():
                raise FileNotFoundError(root / arm / name)

    solutions_path = args.solutions.resolve()
    solutions_sha256 = digest(solutions_path)
    solutions = load(solutions_path)
    records = []
    initial_loss_by_task: dict[str, float] = {}
    matched_keys = (
        "model", "challenge_sha256", "task_ids", "views", "virtual_tokens",
        "steps", "train_batch_size", "train_examples", "decode_batch_size",
        "lora_learning_rate", "lora_r", "lora_alpha", "seed", "injection",
    )
    reference = None
    for arm, (mode, prompt_lr, prompt_steps) in expected.items():
        arm_root = root / arm
        result = load(arm_root / "result.json")
        config = load(arm_root / "config.json")
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered pre-prediction config: {arm}")
        if result["status"] != "complete" or result["task_ids"] != TASK_IDS:
            raise ValueError(f"ID-stop result or panel drift: {arm}")
        if reference is None:
            reference = result
        else:
            drift = [key for key in matched_keys if result.get(key) != reference.get(key)]
            if drift:
                raise ValueError(f"matched LoRA recipe drift in {arm}: {drift}")
        prompt_enabled = arm != "no_id_s64"
        if bool(result["prompt_enabled"]) != prompt_enabled:
            raise ValueError(f"prompt arm identity drift: {arm}")
        if prompt_enabled:
            if result["mode"] != mode or abs(float(result["prompt_learning_rate"]) - prompt_lr) > 1e-12:
                raise ValueError(f"ID recipe drift: {arm}")
            if int(result["prompt_steps"]) != prompt_steps:
                raise ValueError(f"ID stopping horizon drift: {arm}")
        reports = result["task_reports"]
        if any(int(row["optimizer_steps"]) != 64 for row in reports):
            raise ValueError(f"LoRA horizon drift: {arm}")
        expected_prompt_updates = prompt_steps if prompt_enabled else 0
        if any(int(row.get("prompt_optimizer_steps", 0)) != expected_prompt_updates for row in reports):
            raise ValueError(f"ID optimizer accounting drift: {arm}")
        for row in reports:
            task_id = row["task_id"]
            loss = float(row["initial_loss"])
            if task_id in initial_loss_by_task and abs(loss - initial_loss_by_task[task_id]) > 1e-6:
                raise ValueError(f"zero-init initial-loss drift: {arm} {task_id}")
            initial_loss_by_task.setdefault(task_id, loss)
        submission_path = arm_root / "submission.json"
        submission_sha256 = digest(submission_path)
        if result["submission_sha256"] != submission_sha256:
            raise ValueError(f"submission hash mismatch: {arm}")
        receipt = load(arm_root / "score_receipt.json")
        if receipt != result["score_receipt"]:
            raise ValueError(f"score receipt file/result mismatch: {arm}")
        if (
            not receipt["scored_after_submission_was_finalized"]
            or receipt["submission_sha256"] != submission_sha256
            or receipt["solutions_sha256"] != solutions_sha256
        ):
            raise ValueError(f"post-submission score receipt drift: {arm}")
        score = independent_score(load(submission_path), solutions, TASK_IDS)
        for key in ("task_hits", "total_tasks", "query_hits", "total_queries"):
            if int(score[key]) != int(result["score"][key]):
                raise ValueError(f"independent score mismatch: {arm} {key}")
        records.append(
            {
                "arm": arm,
                "mode": mode if prompt_enabled else "none",
                "prompt_learning_rate": prompt_lr if prompt_enabled else None,
                "prompt_steps": expected_prompt_updates,
                **score,
                "submission_sha256": submission_sha256,
            }
        )

    selection = load(root / "selection.json")
    if selection["status"] != "complete":
        raise ValueError("ID-stop selection is incomplete")
    selected_arm = selection["best_id"]["arm"]
    if selected_arm not in expected or selected_arm == "no_id_s64":
        raise ValueError("selected ID arm is not a verified frontier arm")
    report = {
        "status": "verified_complete",
        "root": str(root),
        "solutions_sha256": solutions_sha256,
        "matched_lora_recipe_keys": list(matched_keys),
        "selection_sha256": digest(root / "selection.json"),
        "selected_id_arm": selected_arm,
        "records": records,
    }
    atomic_json(root / "verification.json", report)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
