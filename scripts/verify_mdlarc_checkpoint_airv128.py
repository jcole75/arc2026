#!/usr/bin/env python3
"""Verify one label-safe local mdlARC AIRV128 checkpoint diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from verify_mdlarc_checkpoint_progression import atomic_json, digest, load, verify_eval
from verify_mdlarc_long_private_eval import score_submission


TASK_RNG_SCOPE = "reset torch and CUDA RNG to base seed plus sorted task index before each task"


def verify_task_rng(result: dict[str, Any], task_ids: list[str], base_seed: int = 42) -> None:
    if result.get("task_rng_scope") != TASK_RNG_SCOPE:
        raise ValueError("task-local RNG reset contract is missing")
    if int(result.get("task_rng_base_seed", -1)) != base_seed:
        raise ValueError("unexpected task RNG base seed")
    receipts = {row.get("task_id"): row for row in result["task_receipts"]}
    if set(receipts) != set(task_ids):
        raise ValueError("task RNG receipts do not cover the expected tasks")
    for task_index, task_id in enumerate(task_ids):
        if int(receipts[task_id].get("task_seed", -1)) != base_seed + task_index:
            raise ValueError(f"{task_id}: task RNG seed mismatch")


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compare_replayed_tasks(
    reference_submission: dict[str, Any],
    replay_submission: dict[str, Any],
    solutions: dict[str, Any],
    task_ids: list[str],
) -> dict[str, Any]:
    """Compare the repeated prefix without requiring nondeterministic CUDA byte parity."""
    expected = set(task_ids)
    if set(reference_submission) != expected:
        raise ValueError("reference replay panel drift")
    if not expected <= set(replay_submission):
        raise ValueError("full replay is missing reference tasks")

    reference = {task_id: reference_submission[task_id] for task_id in task_ids}
    replay = {task_id: replay_submission[task_id] for task_id in task_ids}
    panel_solutions = {task_id: solutions[task_id] for task_id in task_ids}
    reference_score = score_submission(reference, panel_solutions)
    replay_score = score_submission(replay, panel_solutions)
    rows = []
    identical = []
    drifted = []
    for task_id in task_ids:
        same = reference[task_id] == replay[task_id]
        (identical if same else drifted).append(task_id)
        rows.append(
            {
                "task_id": task_id,
                "canonical_output_identical": same,
                "reference_output_sha256": canonical_digest(reference[task_id]),
                "replay_output_sha256": canonical_digest(replay[task_id]),
                "reference_task_score": reference_score["per_task"][task_id],
                "replay_task_score": replay_score["per_task"][task_id],
            }
        )

    macro_delta = (
        float(replay_score["macro_best_attempt_cell_accuracy"])
        - float(reference_score["macro_best_attempt_cell_accuracy"])
    )
    return {
        "status": "compared",
        "comparison_scope": "same checkpoint, seed, recipe, and first-10 task prefix",
        "task_count": len(task_ids),
        "canonical_output_identical_task_count": len(identical),
        "canonical_output_identical_task_ids": identical,
        "canonical_output_drifted_task_ids": drifted,
        "reference_score": reference_score,
        "replay_score": replay_score,
        "macro_best_attempt_cell_accuracy_delta": macro_delta,
        "exact_score_delta": float(replay_score["score"]) - float(reference_score["score"]),
        "query_hit_delta": int(replay_score["query_hits"]) - int(reference_score["query_hits"]),
        "exact_and_query_hit_stable": (
            float(replay_score["score"]) == float(reference_score["score"])
            and int(replay_score["query_hits"]) == int(reference_score["query_hits"])
        ),
        "within_one_percentage_point_macro": abs(macro_delta) <= 0.01,
        "tasks": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--ttt-steps", type=int, default=0)
    parser.add_argument("--panel", choices=("full", "first10"), default="full")
    parser.add_argument("--require-task-rng", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    checkpoint = root / "checkpoints" / f"model.epoch{args.epoch:03d}.pt"
    receipt = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
    if args.panel == "full" and args.ttt_steps == 0:
        run_name = f"epoch{args.epoch}_holdout30_airv128"
    elif args.panel == "full" and args.ttt_steps > 0:
        run_name = f"epoch{args.epoch}_holdout30_ttt{args.ttt_steps}_airv128"
    elif args.panel == "first10" and args.ttt_steps > 0:
        run_name = f"epoch{args.epoch}_first10_ttt{args.ttt_steps}_airv128"
    else:
        raise ValueError("first10 requires positive TTT steps")
    run = root / "runs" / run_name
    challenges_path = root / "data" / "holdout30_challenges.json"
    solutions_path = root / "data" / "holdout30_solutions.json"
    manifest = load(root / "data" / "manifest.json")

    if not checkpoint.is_file() or not receipt.is_file():
        raise FileNotFoundError(checkpoint)
    if receipt.read_text(encoding="utf-8").split()[0] != digest(checkpoint):
        raise ValueError("checkpoint receipt mismatch")
    challenges = load(challenges_path)
    if len(challenges) != 30 or any(
        "output" in query for task in challenges.values() for query in task["test"]
    ):
        raise ValueError("holdout30 challenge is not label-safe")
    if digest(challenges_path) != manifest["outputs"]["holdout_challenges"]["sha256"]:
        raise ValueError("challenge manifest mismatch")

    # The run and finalized prediction artifacts are required before labels are
    # loaded or independently scored here.
    for name in ("COMPLETE", "result.json", "progress.json", "submission.json"):
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    if digest(solutions_path) != manifest["outputs"]["holdout_solutions"]["sha256"]:
        raise ValueError("solution manifest mismatch")
    solutions = load(solutions_path)
    if set(solutions) != set(challenges):
        raise ValueError("challenge/solution ID mismatch")

    task_ids = sorted(challenges) if args.panel == "full" else sorted(challenges)[:10]
    evaluation = verify_eval(
        run,
        checkpoint,
        challenges_path,
        solutions,
        task_ids,
        args.ttt_steps,
        128,
    )
    if args.require_task_rng:
        verify_task_rng(load(run / "result.json"), task_ids)
    replay_comparison = None
    if args.panel == "full" and args.ttt_steps > 0:
        reference_run = root / "runs" / f"epoch{args.epoch}_first10_ttt{args.ttt_steps}_airv128"
        if not (reference_run / "VERIFY_COMPLETE").is_file():
            raise FileNotFoundError(reference_run / "VERIFY_COMPLETE")
        reference_ids = sorted(challenges)[:10]
        verify_eval(
            reference_run,
            checkpoint,
            challenges_path,
            solutions,
            reference_ids,
            args.ttt_steps,
            128,
        )
        replay_comparison = compare_replayed_tasks(
            load(reference_run / "submission.json"),
            load(run / "submission.json"),
            solutions,
            reference_ids,
        )
        replay_comparison["reference_run"] = reference_run.name
        replay_comparison["replay_run"] = run.name

    verification = {
        "status": "verified_complete",
        "epoch": args.epoch,
        "panel": args.panel,
        "ttt_steps": args.ttt_steps,
        "task_rng_verified": args.require_task_rng,
        "challenge_sha256": digest(challenges_path),
        "solution_sha256": digest(solutions_path),
        "evaluation": evaluation,
    }
    if replay_comparison is not None:
        verification["first10_replay_comparison"] = replay_comparison
    atomic_json(run / "verification.json", verification)
    (run / "VERIFY_COMPLETE").touch()
    print(verification)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
