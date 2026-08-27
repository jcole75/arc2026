#!/usr/bin/env python3
"""Run a taskwise W1280 batch-1 horizon sweep on one local GPU.

Each ARC parent is adapted in its own process and workspace.  The processes
share no adapted weights, and the model-facing workspaces contain challenges
and frozen training/AIRV rows but no solution file.  Exact scoring happens
only in this host orchestrator after an arm has produced all 30 submissions.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

import run_local_w1280_nested_group_ttt_frontier as frontier


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "local3090-w1280-step1600k-g1-b1-horizon-sweep-20260827"
)
DEFAULT_HORIZONS = (50, 100, 200, 400, 800)
CHECKPOINT = frontier.CHECKPOINT
RUNNER = frontier.RUNNER
SCORER = frontier.SCORER
PYTHON = frontier.PYTHON
BASE_SEED = frontier.BASE_SEED
CONFIG = frontier.CONFIG
SAFE_MAX_WORKERS_3090 = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=list(DEFAULT_HORIZONS),
        help="Optimizer steps per one-task cohort.",
    )
    parser.add_argument("--max-workers", type=int, default=SAFE_MAX_WORKERS_3090)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def fallback_submission(challenges: dict[str, Any]) -> dict[str, Any]:
    return {
        task_id: [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in task["test"]
        ]
        for task_id, task in challenges.items()
    }


def source_parent_by_task() -> dict[str, int]:
    mapping: dict[str, int] = {}
    for parent_index, task_ids in frontier.planned_groups(1):
        if len(task_ids) != 1:
            raise ValueError(f"expected singleton group, got {task_ids}")
        mapping[task_ids[0]] = parent_index
    if len(mapping) != 30:
        raise ValueError(f"expected 30 task mappings, got {len(mapping)}")
    return mapping


def prepare_task_workspace(
    *,
    task_root: Path,
    task_id: str,
    task: dict[str, Any],
    task_index: int,
    parent_index: int,
) -> Path:
    challenges_path = task_root / "suite" / "challenges.json"
    expected_challenges = {task_id: task}
    if challenges_path.exists():
        if read_json(challenges_path) != expected_challenges:
            raise ValueError(f"challenge drift in {challenges_path}")
    else:
        atomic_json(challenges_path, expected_challenges)

    # Deliberately do not write or link a solutions file anywhere below
    # task_root.  Model subprocesses receive no DRM_SOLUTIONS_PATH.
    source_data = (
        frontier.FROZEN_RUN
        / "output"
        / "cohorts"
        / f"cohort_{parent_index:04d}"
        / "data"
    )
    target_data = task_root / "output" / "cohorts" / "cohort_0000" / "data"
    for kind in ("ttt", "airv"):
        frontier.materialize_subset(
            source_data / kind,
            target_data / kind,
            [task_id],
            challenges_path=challenges_path,
            # Each isolated runner sees this task as cohort_0000 and therefore
            # resolves its dataset seed to BASE_SEED.  Keep the frozen subset
            # manifest aligned with that exact single-cohort contract.
            cohort_seed=BASE_SEED,
        )
    if list(task_root.rglob("solutions.json")):
        raise ValueError(f"solution leakage below {task_root}")
    return challenges_path


def task_environment(
    *, task_root: Path, challenges_path: Path, task_id: str, horizon: int
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_VISIBLE_DEVICES": "0",
            "DRM_CHECKPOINT_PATH": str(CHECKPOINT),
            "DRM_CHALLENGES_PATH": str(challenges_path),
            "DRM_OUTPUT_DIR": str(task_root / "output"),
            "DRM_SUBMISSION_PATH": str(task_root / "submission.json"),
            "DRM_SCORE_REPORT_PATH": str(task_root / "score_report.json"),
            "DRM_CONFIG_NAME": CONFIG,
            "DRM_HYDRA_OVERRIDES": (
                "augment_train=true augment_dihedral=true augment_color=true "
                "augment_translate=true optimizer=adam_atan2 lr=6e-5 "
                "lr_min_ratio=1.0 +lr_schedule=constant"
            ),
            "DRM_TASK_GROUP_SIZE": "1",
            "DRM_MAX_GROUP_SIZE": "1",
            "DRM_NUM_GPUS": "1",
            "DRM_BALANCE_COHORT_COSTS": "false",
            "DRM_PUBLIC_MAX_TASKS": "0",
            "DRM_AIRV_TASK_IDS": task_id,
            "DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500",
            "DRM_TTT_MAX_STEPS": str(horizon),
            "DRM_TTT_BUDGET_MODE": "per-cohort",
            "DRM_TTT_BATCH_SIZE": "1",
            "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
            "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "8",
            "DRM_EVAL_BATCH_SIZE": "32",
            "DRM_TTT_SNAPSHOT_EVERY": "0",
            "DRM_SEED": str(BASE_SEED),
            "DRM_EVAL_SEED": str(BASE_SEED),
            "DRM_TTT_EMA_RATE": "0.999",
            "DRM_LR_WARMUP_FRACTION": "0",
            "DRM_OOM_RETRIES": "0",
            "DRM_COMPILE": "false",
            "DRM_RESUME": "true",
            "DRM_DEADLINE_SECONDS": "0",
            "DRM_DEADLINE_BUFFER_SECONDS": "0",
            "DRM_PROGRESS_INTERVAL_SECONDS": "60",
            "DRM_TTT_DETERMINISTIC": "true",
            "DRM_TTT_DETERMINISTIC_SDPA_BACKEND": "flash",
        }
    )
    env.pop("DRM_SOLUTIONS_PATH", None)
    env.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    return env


def run_task(
    *, arm_root: Path, task_id: str, task: dict[str, Any], task_index: int,
    parent_index: int, horizon: int
) -> dict[str, Any]:
    task_root = arm_root / "tasks" / f"{task_index:02d}_{task_id}"
    complete = task_root / "COMPLETE"
    if complete.is_file():
        return read_json(task_root / "result.json")
    challenges_path = prepare_task_workspace(
        task_root=task_root,
        task_id=task_id,
        task=task,
        task_index=task_index,
        parent_index=parent_index,
    )
    started = time.time()
    with (task_root / "run.log").open("a", encoding="utf-8") as log_handle:
        process = subprocess.run(
            [str(PYTHON), "-u", str(RUNNER)],
            cwd=ROOT,
            env=task_environment(
                task_root=task_root,
                challenges_path=challenges_path,
                task_id=task_id,
                horizon=horizon,
            ),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if process.returncode:
        raise RuntimeError(f"{task_id} runner exited {process.returncode}")
    report = read_json(task_root / "output" / "run_report.json")
    cohort = report["cohorts"]["cohort_0000"]
    if cohort.get("status") != "complete":
        raise RuntimeError(f"{task_id} incomplete: {cohort.get('status')}")
    submission = read_json(task_root / "submission.json")
    if list(submission) != [task_id] or len(submission[task_id]) != len(task["test"]):
        raise ValueError(f"submission structure mismatch for {task_id}")
    result = {
        "task_id": task_id,
        "task_index": task_index,
        "horizon": horizon,
        "seconds": time.time() - started,
        "runner_seconds": cohort.get("seconds"),
        "submission": submission[task_id],
        "adapted_checkpoint": cohort.get("adapted_checkpoint"),
        "ttt_batch_size": cohort.get("ttt_batch_size"),
        "status": "complete",
    }
    atomic_json(task_root / "result.json", result)
    complete.touch()
    return result


def score_arm(arm_root: Path, challenges: dict[str, Any]) -> dict[str, Any]:
    subprocess.run(
        [
            str(PYTHON),
            str(SCORER),
            "--submission",
            str(arm_root / "submission.json"),
            "--solutions",
            str(frontier.FROZEN_RUN.parent / "suites" / "g15_3500" / "solutions.json"),
            "--challenges",
            str(arm_root / "challenges.json"),
            "--output",
            str(arm_root / "official_score.json"),
        ],
        cwd=ROOT,
        check=True,
    )
    return read_json(arm_root / "official_score.json")


def run_arm(
    *, run_root: Path, horizon: int, max_workers: int,
    challenges: dict[str, Any], parent_map: dict[str, int]
) -> dict[str, Any]:
    arm_root = run_root / f"g1_b1_s{horizon}_total{30 * horizon}"
    arm_root.mkdir(parents=True, exist_ok=True)
    atomic_json(arm_root / "challenges.json", challenges)
    merged = fallback_submission(challenges)
    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def execute(item: tuple[int, tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        task_index, (task_id, task) = item
        row = run_task(
            arm_root=arm_root,
            task_id=task_id,
            task=task,
            task_index=task_index,
            parent_index=parent_map[task_id],
            horizon=horizon,
        )
        with lock:
            merged[task_id] = row["submission"]
            atomic_json(arm_root / "submission.json", merged)
            results.append(row)
            atomic_json(
                arm_root / "progress.json",
                {
                    "status": "running",
                    "horizon": horizon,
                    "max_workers": max_workers,
                    "completed": len(results),
                    "expected": len(challenges),
                    "results": sorted(results, key=lambda value: value["task_index"]),
                },
            )
        return row

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(execute, item) for item in enumerate(challenges.items())]
        for future in as_completed(futures):
            future.result()
    official = score_arm(arm_root, challenges)
    summary = {
        "status": "complete",
        "horizon": horizon,
        "batch_size": 1,
        "group_size": 1,
        "max_workers": max_workers,
        "task_count": len(challenges),
        "total_optimizer_steps": len(challenges) * horizon,
        "official": official,
        "results": sorted(results, key=lambda value: value["task_index"]),
    }
    atomic_json(arm_root / "summary.json", summary)
    (arm_root / "COMPLETE").touch()
    return summary


def validate_preflight(max_workers: int, horizons: list[int]) -> None:
    frontier.validate_preflight()
    if not 1 <= max_workers <= SAFE_MAX_WORKERS_3090:
        raise ValueError(
            f"max-workers must be 1..{SAFE_MAX_WORKERS_3090}; a measured batch-1 "
            "worker peaks near 2.45 GiB, so 12 workers exceed a 24 GiB 3090"
        )
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("horizons must be positive")


def main() -> int:
    args = parse_args()
    validate_preflight(args.max_workers, args.horizons)
    challenges = read_json(
        frontier.FROZEN_RUN.parent / "suites" / "g15_3500" / "challenges.json"
    )
    parent_map = source_parent_by_task()
    protocol = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "frozen_run": str(frontier.FROZEN_RUN),
        "challenge_sha256": sha256_file(
            frontier.FROZEN_RUN.parent / "suites" / "g15_3500" / "challenges.json"
        ),
        "task_count": len(challenges),
        "group_size": 1,
        "batch_size": 1,
        "max_workers": args.max_workers,
        "horizons": args.horizons,
        "lr": 6e-5,
        "lr_schedule": "constant",
        "warmup_fraction": 0.0,
        "airv": 8,
        "solutions_mounted_to_task_workspaces": False,
    }
    args.run_root.mkdir(parents=True, exist_ok=True)
    atomic_json(args.run_root / "protocol.json", protocol)
    if args.dry_run:
        print(json.dumps(protocol, indent=2))
        return 0
    summaries = []
    for horizon in args.horizons:
        summaries.append(
            run_arm(
                run_root=args.run_root,
                horizon=horizon,
                max_workers=args.max_workers,
                challenges=challenges,
                parent_map=parent_map,
            )
        )
        atomic_json(
            args.run_root / "sweep_summary.json",
            {"status": "running", "protocol": protocol, "arms": summaries},
        )
    atomic_json(
        args.run_root / "sweep_summary.json",
        {"status": "complete", "protocol": protocol, "arms": summaries},
    )
    (args.run_root / "COMPLETE").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
