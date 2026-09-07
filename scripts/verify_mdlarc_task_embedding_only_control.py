#!/usr/bin/env python3
"""Verify the fixed epoch-500 mdlARC task-embedding-only TTT control."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from verify_mdlarc_checkpoint_airv128 import TASK_RNG_SCOPE, verify_task_rng
from verify_mdlarc_long_private_eval import score_submission


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--adamw-lr", type=float, default=0.0001)
    args = parser.parse_args()

    root = args.root.resolve()
    run = args.run_dir.resolve()
    checkpoint = root / "checkpoints" / "model.epoch500.pt"
    checkpoint_receipt = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
    challenges_path = root / "data" / "holdout30_challenges.json"
    solutions_path = root / "data" / "holdout30_solutions.json"
    manifest = load(root / "data" / "manifest.json")

    if checkpoint_receipt.read_text(encoding="utf-8").split()[0] != digest(checkpoint):
        raise ValueError("checkpoint hash receipt mismatch")
    challenges = load(challenges_path)
    if len(challenges) != 30 or any(
        "output" in query for task in challenges.values() for query in task["test"]
    ):
        raise ValueError("challenge file is not a label-safe holdout30")
    if digest(challenges_path) != manifest["outputs"]["holdout_challenges"]["sha256"]:
        raise ValueError("challenge hash does not match the manifest")

    # Require finalized predictions before opening the solution file.
    for name in ("COMPLETE", "result.json", "progress.json", "submission.json"):
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    if digest(solutions_path) != manifest["outputs"]["holdout_solutions"]["sha256"]:
        raise ValueError("solution hash does not match the manifest")
    solutions = load(solutions_path)

    result = load(run / "result.json")
    submission = load(run / "submission.json")
    task_ids = sorted(challenges)[:10]
    expected = set(task_ids)
    if set(submission) != expected:
        raise ValueError("submission panel drift")
    if result.get("protocol") != "task-local task-embedding-only TTT from a fresh checkpoint plus AIRV":
        raise ValueError("unexpected protocol")
    expected_fields = {
        "ttt_train_scope": "task_embedding",
        "trainable_parameter_names": ["example_embedding.weight"],
        "ttt_steps_per_task": 1000,
        "ttt_complete_task_batch_cap": 32,
        "ttt_max_augments": 300,
        "ttt_normuon_lr": 0.0001,
        "ttt_adamw_lr": args.adamw_lr,
        "ttt_ema_rate": 0.999,
        "airv_views": 128,
        "eval_batch_size": 32,
        "task_rng_scope": TASK_RNG_SCOPE,
        "task_rng_base_seed": 42,
        "evaluated_task_count": 10,
        "new_task_count": 30,
        "unseen_task_embedding_init": "mean_pretrained_task_embedding",
    }
    for key, expected_value in expected_fields.items():
        if result.get(key) != expected_value:
            raise ValueError(f"{key}: expected {expected_value!r}, got {result.get(key)!r}")
    if result.get("checkpoint_sha256") != digest(checkpoint):
        raise ValueError("result checkpoint hash mismatch")
    if result.get("challenges_sha256") != digest(challenges_path):
        raise ValueError("result challenge hash mismatch")
    verify_task_rng(result, task_ids)

    panel_solutions = {task_id: solutions[task_id] for task_id in task_ids}
    independent_score = score_submission(submission, panel_solutions)
    embedded = result.get("score")
    if not isinstance(embedded, dict) or float(embedded.get("score", -1)) != float(independent_score["score"]):
        raise ValueError("embedded exact score does not match independent scoring")

    verification = {
        "status": "verified_complete",
        "protocol": result["protocol"],
        "checkpoint_sha256": digest(checkpoint),
        "challenges_sha256": digest(challenges_path),
        "solutions_sha256": digest(solutions_path),
        "evaluator_sha256": digest(args.evaluator.resolve()),
        "submission_sha256": digest(run / "submission.json"),
        "result_sha256": digest(run / "result.json"),
        "progress_sha256": digest(run / "progress.json"),
        "task_rng_verified": True,
        "ttt_train_scope": result["ttt_train_scope"],
        "ttt_steps_per_task": result["ttt_steps_per_task"],
        "ttt_adamw_lr": result["ttt_adamw_lr"],
        "airv_views": result["airv_views"],
        "elapsed_seconds": result["elapsed_seconds"],
        "trainable_parameter_names": result["trainable_parameter_names"],
        "trainable_parameter_count": result["trainable_parameter_count"],
        "independent_score": independent_score,
    }
    atomic_json(run / "verification.json", verification)
    (run / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
