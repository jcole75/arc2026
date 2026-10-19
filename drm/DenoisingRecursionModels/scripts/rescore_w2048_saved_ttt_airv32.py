#!/usr/bin/env python3
"""Run AIRV-32 on completed local W2048 TTT adapters without retraining."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.build_arc_submission_dataset import build_submission_dataset
from kaggle_drm_runner import repair_submission, validate_submission

ARMS = ("g3_s1750_b12_cosine", "g6_s3500_b12_cosine")
CONFIG = "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
OVERRIDES = (
    "support_aux_loss=none",
    "support_aux_weight=0",
    "augment_train=true",
    "augment_dihedral=true",
    "augment_color=true",
    "augment_translate=true",
    "optimizer=adam_atan2",
    "lr=6e-5",
    "lr_min_ratio=0.1",
    "+lr_schedule=cosine",
)


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_exact(submission: dict, solutions: dict) -> dict:
    task_results = {}
    first_hits = second_hits = 0
    for task_id, targets in solutions.items():
        rows = submission[task_id]
        if len(rows) != len(targets):
            raise ValueError(f"query count mismatch: {task_id}")
        first = [row["attempt_1"] == target for row, target in zip(rows, targets)]
        top2 = [
            row["attempt_1"] == target or row["attempt_2"] == target
            for row, target in zip(rows, targets)
        ]
        first_hits += sum(first)
        second_hits += sum(top2)
        task_results[task_id] = {
            "query_count": len(targets),
            "attempt_1_query_hits": first,
            "top_2_query_hits": top2,
            "top_2_task_solved": all(top2),
        }
    return {
        "task_count": len(solutions),
        "query_count": sum(len(targets) for targets in solutions.values()),
        "attempt_1_query_hits": first_hits,
        "top_2_query_hits": second_hits,
        "fully_solved_task_count": sum(row["top_2_task_solved"] for row in task_results.values()),
        "task_results": task_results,
    }


def run_arm(*, base: Path, arm: str, challenges: dict, solutions: dict, challenge_sha: str) -> None:
    source = base / arm
    if not (source / "COMPLETE").is_file() or not (source / "STEP_BUDGET_VALIDATED").is_file():
        raise ValueError(f"source TTT arm is not validated complete: {source}")
    report = read_json(source / "output/run_report.json")
    out = base / "airv32_rescore" / arm
    out.mkdir(parents=True, exist_ok=True)
    arm_started = time.monotonic()
    merged = {}
    for label, row in sorted(report["cohorts"].items()):
        ckpt = Path(row["adapted_checkpoint"])
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        ids = row["airv_task_ids"]
        cohort = out / label
        data = cohort / "data"
        manifest_path = data / "submission_dataset_manifest.json"
        seed = 20260817 + int(label.rsplit("_", 1)[1])
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
        else:
            manifest = build_submission_dataset(
                challenges_path=base / "suite/challenges.json",
                output_dir=data,
                task_ids=ids,
                num_aug=32,
                seed=seed,
            )
        expected = {
            "source_sha256": challenge_sha,
            "task_ids": ids,
            "num_aug": 32,
            "seed": seed,
            "query_labels_available": False,
        }
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError(f"AIRV dataset manifest mismatch: {cohort}")
        eval_dir = cohort / "eval"
        submissions = sorted(eval_dir.glob("step_*/evaluators/ARC/submission.json"))
        if not submissions:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT)
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["WANDB_MODE"] = "disabled"
            command = [
                sys.executable, "-u", "evaluate_checkpoint.py",
                "--config-name", CONFIG,
                "--checkpoint", str(ckpt),
                "--output-dir", str(eval_dir),
                "global_batch_size=32",
                f"data_paths=[{data}]",
                f"data_paths_test=[{data}]",
                "eval_seed=20260817",
                "eval_trajectory_mode=off",
                *OVERRIDES,
            ]
            write_json(cohort / "evaluation_command.json", command)
            print(f"[{arm}/{label}] AIRV-32 views={manifest['realized_query_view_examples']}", flush=True)
            with (cohort / "eval.log").open("a") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            submissions = sorted(eval_dir.glob("step_*/evaluators/ARC/submission.json"))
        if len(submissions) != 1:
            raise ValueError(f"expected one evaluator submission in {eval_dir}: {submissions}")
        submission, repair = repair_submission(
            read_json(submissions[0]), challenges, expected_task_ids=ids
        )
        if repair["status"] != "clean":
            raise ValueError(f"submission repair required: {arm}/{label}: {repair}")
        if set(merged) & set(submission):
            raise ValueError(f"duplicate task IDs in {arm}/{label}")
        merged.update(submission)
        write_json(cohort / "submission.json", submission)
        write_json(cohort / "submission_repair.json", repair)
        (cohort / "COMPLETE").touch()
    validate_submission(merged, challenges, expected_task_ids=list(challenges))
    score = score_exact(merged, solutions)
    score.update({
        "arm": arm,
        "airv_augmentations_per_test_item": 32,
        "challenge_sha256": challenge_sha,
        "source_ttt_run_report": str(source / "output/run_report.json"),
        "seconds_this_invocation": time.monotonic() - arm_started,
    })
    write_json(out / "submission.json", merged)
    write_json(out / "exact_score.json", score)
    (out / "COMPLETE").touch()
    print(f"[{arm}] exact top-2 {score['top_2_query_hits']}/{score['query_count']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    base = args.run_root.resolve()
    with (base / "airv32_rescore.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        challenges_path = base / "suite/challenges.json"
        challenges = read_json(challenges_path)
        solutions = read_json(base / "suite/solutions.json")
        if set(challenges) != set(solutions) or len(challenges) != 12:
            raise ValueError("expected the frozen 12-task screen suite")
        if any("output" in query for task in challenges.values() for query in task["test"]):
            raise ValueError("test outputs leaked into challenges")
        if sha256(challenges_path) != "ee3e43d24fa3097dc6069cf5e87ad5d0a721047c40ca06cc29aeca9345118787":
            raise ValueError("challenge panel hash changed")
        challenge_sha = sha256(challenges_path)
        for arm in ARMS:
            if (base / "airv32_rescore" / arm / "COMPLETE").is_file():
                print(f"[{arm}] already complete", flush=True)
                continue
            run_arm(base=base, arm=arm, challenges=challenges,
                    solutions=solutions, challenge_sha=challenge_sha)
        (base / "airv32_rescore" / "COMPLETE").touch()


if __name__ == "__main__":
    main()
