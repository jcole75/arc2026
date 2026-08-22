#!/usr/bin/env python3
"""Run a frozen-data W1280 small-group TTT frontier on holdout30.

The established results already compare matched compute at g15 and g30. This
frontier asks the missing question: after splitting the frozen g15 cohorts into
clean groups of five, does giving each g5 cohort more than its matched 1,167
steps improve over both g5 matched compute and the g15/3500 winner? Every arm
reuses the exact task rows from the frozen g15/3500 run; no ARC views are rebuilt.
After the g5 curve, equal-compute g3 and taskwise g1 arms search for the best
smaller group while conditional upper arms bracket each promising horizon.
"""

from __future__ import annotations

import hashlib
from itertools import pairwise
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("DRM_PYTHON", "/home/jcole75/arc2026/.venv/bin/python"))
CHECKPOINT = Path(
    os.environ.get(
        "DRM_SOURCE_CHECKPOINT",
        "/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1600000",
    )
)
EXPECTED_CHECKPOINT_SHA256 = "d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"
FROZEN_RUN = Path(
    os.environ.get(
        "DRM_FROZEN_G15_RUN",
        "/media/jcole75/8T/arc2026-runs/"
        "drm_w1280_holdout30_horizon_explore_20260817/g15_3500",
    )
)
RUN_ROOT = Path(
    os.environ.get(
        "DRM_RUN_ROOT",
        "/media/jcole75/8T/arc2026-runs/"
        "drm_w1280_step1600k_nested_group_ttt_frontier_20260821",
    )
)
SCORER = ROOT / "scripts" / "score_holdout30_official.py"
RUNNER = ROOT / "kaggle_drm_runner.py"
CONFIG = "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"
BASE_SEED = 20260817
BASELINE = {
    "label": "g15_3500_existing",
    "group_size": 15,
    "cohort_count": 2,
    "steps_per_cohort": 3500,
    "total_updates": 7000,
    "official_points": 4.166666666666667,
    "official_fraction": "25/6",
    "source": str(FROZEN_RUN / "official_score.json"),
}
COMPLETED_ARMS = (
    (5, 1167, "compute_matched"),
    (5, 1500, "extra_exposure"),
    (5, 1750, "extra_exposure"),
    (5, 2333, "extra_exposure"),
)
CONTINUATION_ARMS = (
    (5, 2750, "g5_upper_boundary"),
    (3, 1400, "same_14k_compute_smaller_group"),
    (1, 467, "same_14k_compute_smaller_group"),
    (5, 3500, "g5_upper_boundary"),
)
EXPECTED_FROZEN_TREE_SHA256 = {
    (0, "ttt"): "285180181fe52dd62d326aa47ffbb879034f1ff439fdfb687a65eb146c61abe8",
    (0, "airv"): "9eeb00e64ca2a6b34252eb3b14652a9f9228331e1298a735511adf9516fe6969",
    (1, "ttt"): "1b682552d2cb57893bbc16f151a70330ec09e3bfc24cc88b8b60e808ac43bad5",
    (1, "airv"): "2e7b1352905baf5c569982212a31b7c8e82bf3b26b8ec48ebfac176bb344b768",
}


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        digest.update(f"{sha256_file(path)}  ./{path.relative_to(root)}\n".encode())
    return digest.hexdigest()


def partition_parent(
    task_ids: list[str], challenges: dict[str, Any], group_size: int
) -> list[list[str]]:
    """LPT-balance support rows while never crossing an established g15 cohort."""
    if len(task_ids) % group_size:
        raise ValueError(f"group size {group_size} does not divide parent size {len(task_ids)}")
    count = len(task_ids) // group_size
    bins: list[list[str]] = [[] for _ in range(count)]
    weights = [0] * count
    order = {task_id: index for index, task_id in enumerate(task_ids)}
    ranked = sorted(
        task_ids,
        key=lambda task_id: (len(challenges[task_id]["train"]), -order[task_id]),
        reverse=True,
    )
    for task_id in ranked:
        choices = [index for index, values in enumerate(bins) if len(values) < group_size]
        target = min(choices, key=lambda index: (weights[index], len(bins[index]), index))
        bins[target].append(task_id)
        weights[target] += len(challenges[task_id]["train"])
    return bins


def planned_groups(group_size: int) -> list[tuple[int, list[str]]]:
    report = read_json(FROZEN_RUN / "output" / "run_report.json")
    challenges = read_json(FROZEN_RUN.parent / "suites" / "g15_3500" / "challenges.json")
    groups: list[tuple[int, list[str]]] = []
    cohort_rows = report["cohorts"]
    if isinstance(cohort_rows, dict):
        cohort_rows = [cohort_rows[key] for key in sorted(cohort_rows)]
    for parent_index, cohort in enumerate(cohort_rows):
        parent_ids = list(cohort["task_ids"])
        for task_ids in partition_parent(parent_ids, challenges, group_size):
            groups.append((parent_index, task_ids))
    flattened = [task_id for _, task_ids in groups for task_id in task_ids]
    if len(flattened) != 30 or len(set(flattened)) != 30:
        raise ValueError("nested partition does not cover holdout30 exactly once")
    return groups


def subset_split(
    source: Path,
    target: Path,
    old_identifier_ids: list[int],
    identifier_remap: dict[int, int],
    group_sizes: list[int],
) -> None:
    target.mkdir(parents=True)
    metadata = read_json(source / "dataset.json")
    puzzle_ids = np.load(source / "all__puzzle_identifiers.npy")
    puzzle_offsets = np.load(source / "all__puzzle_indices.npy")
    positions = {int(identifier): index for index, identifier in enumerate(puzzle_ids)}
    if len(positions) != len(puzzle_ids):
        raise ValueError(f"duplicate puzzle identifiers in {source}")
    inputs = np.load(source / "all__inputs.npy", mmap_mode="r")
    labels = np.load(source / "all__labels.npy", mmap_mode="r")
    input_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    offsets = [0]
    for identifier in old_identifier_ids:
        puzzle_index = positions[identifier]
        start, stop = map(int, puzzle_offsets[puzzle_index : puzzle_index + 2])
        input_parts.append(np.asarray(inputs[start:stop]))
        label_parts.append(np.asarray(labels[start:stop]))
        offsets.append(offsets[-1] + stop - start)
    output_inputs = np.concatenate(input_parts)
    output_labels = np.concatenate(label_parts)
    np.save(target / "all__inputs.npy", output_inputs)
    np.save(target / "all__labels.npy", output_labels)
    np.save(
        target / "all__puzzle_identifiers.npy",
        np.asarray([identifier_remap[value] for value in old_identifier_ids], dtype=np.int32),
    )
    np.save(target / "all__puzzle_indices.npy", np.asarray(offsets, dtype=np.int32))
    group_offsets = [0]
    for size in group_sizes:
        group_offsets.append(group_offsets[-1] + size)
    np.save(target / "all__group_indices.npy", np.asarray(group_offsets, dtype=np.int32))
    metadata.update(
        {
            "num_puzzle_identifiers": len(old_identifier_ids) + 1,
            "total_groups": len(group_sizes),
            "total_puzzles": len(old_identifier_ids),
            "mean_puzzle_examples": len(output_inputs) / len(old_identifier_ids),
            "blank_identifier_id": 0,
        }
    )
    write_json(target / "dataset.json", metadata)


def materialize_subset(
    source: Path,
    target: Path,
    task_ids: list[str],
    *,
    challenges_path: Path,
    cohort_seed: int,
) -> None:
    if target.exists():
        manifest = read_json(target / "submission_dataset_manifest.json")
        expected = {
            "task_ids": task_ids,
            "source_sha256": sha256_file(challenges_path),
            "seed": cohort_seed,
        }
        mismatches = {
            key: (manifest.get(key), value)
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatches:
            raise ValueError(f"cached frozen subset mismatch at {target}: {mismatches}")
        return

    identifiers = read_json(source / "identifiers.json")
    source_groups = np.load(source / "train" / "all__group_indices.npy")
    source_puzzle_ids = np.load(source / "train" / "all__puzzle_identifiers.npy")
    task_to_group: dict[str, list[int]] = {}
    for start, stop in pairwise(source_groups):
        puzzle_identifier_ids = list(map(int, source_puzzle_ids[int(start) : int(stop)]))
        names = [identifiers[value] for value in puzzle_identifier_ids]
        parent = names[0].split("|||", 1)[0]
        if any(name.split("|||", 1)[0] != parent for name in names):
            raise ValueError(f"mixed parent task inside frozen group at {source}")
        task_to_group[parent] = puzzle_identifier_ids
    missing = [task_id for task_id in task_ids if task_id not in task_to_group]
    if missing:
        raise ValueError(f"tasks missing from frozen dataset {source}: {missing}")
    chosen_groups = [task_to_group[task_id] for task_id in task_ids]
    chosen = [identifier for group in chosen_groups for identifier in group]
    group_sizes = [len(group) for group in chosen_groups]
    remap = {old: new for new, old in enumerate(chosen, start=1)}
    target.mkdir(parents=True)
    for split in ("train", "test"):
        subset_split(source / split, target / split, chosen, remap, group_sizes)
    chosen_names = [identifiers[value] for value in chosen]
    write_json(target / "identifiers.json", [identifiers[0], *chosen_names])
    puzzles = read_json(source / "test_puzzles.json")
    write_json(target / "test_puzzles.json", {task_id: puzzles[task_id] for task_id in task_ids})
    source_challenges = read_json(source / "source" / "arc_submission_test_challenges.json")
    write_json(
        target / "source" / "arc_submission_test_challenges.json",
        {task_id: source_challenges[task_id] for task_id in task_ids},
    )
    original = read_json(source / "submission_dataset_manifest.json")
    train_meta = read_json(target / "train" / "dataset.json")
    test_meta = read_json(target / "test" / "dataset.json")
    manifest = {
        **original,
        "source": str(challenges_path),
        "source_sha256": sha256_file(challenges_path),
        "task_ids": task_ids,
        "task_count": len(task_ids),
        "support_pair_count": round(
            train_meta["total_puzzles"] * train_meta["mean_puzzle_examples"]
            / (int(original["num_aug"]) + 1)
        ),
        "query_count": sum(len(puzzles[task_id]["test"]) for task_id in task_ids),
        "realized_parent_views": int(train_meta["total_puzzles"]),
        "realized_support_view_examples": round(
            train_meta["total_puzzles"] * train_meta["mean_puzzle_examples"]
        ),
        "realized_query_view_examples": round(
            test_meta["total_puzzles"] * test_meta["mean_puzzle_examples"]
        ),
        # `seed` is the runner cache key. The actual rows retain the frozen
        # parent's materialization seed, recorded separately and immutably.
        "seed": cohort_seed,
        "frozen_materialization_seed": original["seed"],
        "derived_from_frozen_dataset": str(source.resolve()),
        "derived_without_rebuilding_views": True,
    }
    write_json(target / "submission_dataset_manifest.json", manifest)
    validate_subset(target, task_ids, chosen_names, group_sizes)


def validate_subset(
    root: Path, task_ids: list[str], chosen_names: list[str], group_sizes: list[int]
) -> None:
    identifiers = read_json(root / "identifiers.json")
    puzzles = read_json(root / "test_puzzles.json")
    if identifiers != ["<blank>", *chosen_names] or list(puzzles) != task_ids:
        raise ValueError(f"identifier contract mismatch in {root}")
    if any(name.split("|||", 1)[0] not in puzzles for name in chosen_names):
        raise ValueError(f"augmented identifier resolves outside task subset in {root}")
    for split in ("train", "test"):
        split_root = root / split
        metadata = read_json(split_root / "dataset.json")
        puzzle_ids = np.load(split_root / "all__puzzle_identifiers.npy")
        offsets = np.load(split_root / "all__puzzle_indices.npy")
        groups = np.load(split_root / "all__group_indices.npy")
        inputs = np.load(split_root / "all__inputs.npy", mmap_mode="r")
        labels = np.load(split_root / "all__labels.npy", mmap_mode="r")
        expected_ids = list(range(1, len(chosen_names) + 1))
        if list(map(int, puzzle_ids)) != expected_ids:
            raise ValueError(f"noncompact puzzle identifiers in {split_root}")
        expected_groups = [0]
        for size in group_sizes:
            expected_groups.append(expected_groups[-1] + size)
        if list(map(int, groups)) != expected_groups:
            raise ValueError(f"noncompact group indices in {split_root}")
        if int(offsets[-1]) != len(inputs) or len(inputs) != len(labels):
            raise ValueError(f"row boundary mismatch in {split_root}")
        if metadata["num_puzzle_identifiers"] != len(chosen_names) + 1:
            raise ValueError(f"metadata identifier mismatch in {split_root}")
        if metadata["total_groups"] != len(task_ids):
            raise ValueError(f"metadata group count mismatch in {split_root}")


def prepare_arm(label: str, group_size: int) -> tuple[Path, list[tuple[int, list[str]]]]:
    arm = RUN_ROOT / label
    groups = planned_groups(group_size)
    source_challenges = read_json(FROZEN_RUN.parent / "suites" / "g15_3500" / "challenges.json")
    source_solutions = read_json(FROZEN_RUN.parent / "suites" / "g15_3500" / "solutions.json")
    ordered_ids = [task_id for _, task_ids in groups for task_id in task_ids]
    challenges_path = arm / "suite" / "challenges.json"
    solutions_path = arm / "suite" / "solutions.json"
    ordered_challenges = {task_id: source_challenges[task_id] for task_id in ordered_ids}
    ordered_solutions = {task_id: source_solutions[task_id] for task_id in ordered_ids}
    if challenges_path.exists():
        if read_json(challenges_path) != ordered_challenges:
            raise ValueError(f"existing challenge order mismatch: {challenges_path}")
    else:
        write_json(challenges_path, ordered_challenges)
        write_json(solutions_path, ordered_solutions)

    for cohort_index, (parent_index, task_ids) in enumerate(groups):
        source_data = FROZEN_RUN / "output" / "cohorts" / f"cohort_{parent_index:04d}" / "data"
        target_data = arm / "output" / "cohorts" / f"cohort_{cohort_index:04d}" / "data"
        for kind in ("ttt", "airv"):
            materialize_subset(
                source_data / kind,
                target_data / kind,
                task_ids,
                challenges_path=challenges_path,
                cohort_seed=BASE_SEED + cohort_index,
            )
    write_json(
        arm / "frozen_nested_protocol.json",
        {
            "checkpoint": str(CHECKPOINT),
            "checkpoint_sha256": sha256_file(CHECKPOINT),
            "frozen_source": str(FROZEN_RUN),
            "group_size": group_size,
            "groups": [
                {"parent_g15_cohort": parent, "task_ids": task_ids}
                for parent, task_ids in groups
            ],
            "views_rebuilt": False,
            "cohort_balance": "support_pair_lpt_within_each_frozen_g15_parent",
        },
    )
    return arm, groups


def score_arm(arm: Path) -> dict[str, Any]:
    official_path = arm / "official_score.json"
    subprocess.run(
        [
            str(PYTHON),
            str(SCORER),
            "--submission",
            str(arm / "submission.json"),
            "--solutions",
            str(arm / "suite" / "solutions.json"),
            "--challenges",
            str(arm / "suite" / "challenges.json"),
            "--output",
            str(official_path),
        ],
        cwd=ROOT,
        check=True,
    )
    official = read_json(official_path)
    direct = read_json(arm / "score_report.json")
    return {"official": official, "direct": direct}


def run_arm(
    group_size: int,
    steps: int,
    *,
    phase: str,
    schedule_label: str = "",
    lr: float = 6e-5,
    lr_min_ratio: float = 0.1,
    lr_schedule: str = "cosine",
    warmup_fraction: float = 1 / 7,
) -> dict[str, Any]:
    cohort_count = 30 // group_size
    label = f"g{group_size}_s{steps}_total{cohort_count * steps}"
    if schedule_label:
        label += f"_{schedule_label}"
    arm, groups = prepare_arm(label, group_size)
    if not (arm / "COMPLETE").is_file():
        env = os.environ.copy()
        ordered_ids = [task_id for _, task_ids in groups for task_id in task_ids]
        env.update(
            {
                "PYTHONPATH": str(ROOT),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "DRM_CHECKPOINT_PATH": str(CHECKPOINT),
                "DRM_CHALLENGES_PATH": str(arm / "suite" / "challenges.json"),
                "DRM_SOLUTIONS_PATH": str(arm / "suite" / "solutions.json"),
                "DRM_OUTPUT_DIR": str(arm / "output"),
                "DRM_SUBMISSION_PATH": str(arm / "submission.json"),
                "DRM_SCORE_REPORT_PATH": str(arm / "score_report.json"),
                "DRM_CONFIG_NAME": CONFIG,
                "DRM_HYDRA_OVERRIDES": (
                    "augment_train=true augment_dihedral=true augment_color=true "
                    f"augment_translate=true optimizer=adam_atan2 lr={lr} "
                    f"lr_min_ratio={lr_min_ratio} +lr_schedule={lr_schedule}"
                ),
                "DRM_TASK_GROUP_SIZE": str(group_size),
                "DRM_MAX_GROUP_SIZE": str(group_size),
                "DRM_NUM_GPUS": "1",
                "DRM_BALANCE_COHORT_COSTS": "false",
                "DRM_PUBLIC_MAX_TASKS": "0",
                "DRM_AIRV_TASK_IDS": ",".join(ordered_ids),
                "DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500",
                "DRM_TTT_MAX_STEPS": str(steps),
                "DRM_TTT_BUDGET_MODE": "per-cohort",
                "DRM_TTT_BATCH_SIZE": "12",
                "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
                "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "8",
                "DRM_EVAL_BATCH_SIZE": "32",
                "DRM_TTT_SNAPSHOT_EVERY": "0",
                "DRM_SEED": str(BASE_SEED),
                "DRM_EVAL_SEED": str(BASE_SEED),
                "DRM_TTT_EMA_RATE": "0.999",
                "DRM_LR_WARMUP_FRACTION": str(warmup_fraction),
                "DRM_OOM_RETRIES": "3",
                "DRM_COMPILE": "false",
                "DRM_RESUME": "true",
                "DRM_DEADLINE_SECONDS": "0",
                "DRM_DEADLINE_BUFFER_SECONDS": "0",
                "DRM_PROGRESS_INTERVAL_SECONDS": "60",
                "DRM_TTT_DETERMINISTIC": "true",
                "DRM_TTT_DETERMINISTIC_SDPA_BACKEND": "flash",
            }
        )
        env.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        log(
            f"start {label}: group={group_size}, cohorts={cohort_count}, "
            f"steps/cohort={steps}, total_updates={cohort_count * steps}"
        )
        with (arm / "run.log").open("a", encoding="utf-8") as handle:
            process = subprocess.Popen(
                [str(PYTHON), "-u", str(RUNNER)],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(f"[{label}] {line}", end="", flush=True)
            return_code = process.wait()
            if return_code:
                raise subprocess.CalledProcessError(return_code, process.args)
        (arm / "COMPLETE").touch()
    scores = score_arm(arm)
    result = {
        "label": label,
        "phase": phase,
        "group_size": group_size,
        "cohort_count": cohort_count,
        "steps_per_cohort": steps,
        "total_updates": cohort_count * steps,
        "lr": lr,
        "lr_min_ratio": lr_min_ratio,
        "lr_schedule": lr_schedule,
        "warmup_fraction": warmup_fraction,
        "official_points": scores["official"]["points"],
        "official_fraction": scores["official"]["points_fraction"],
        "official_accuracy": scores["official"]["official"],
        "top1_query_hits": scores["direct"]["attempt_1_query_hits"],
        "top2_query_hits": scores["direct"]["top_2_query_hits"],
        "top1_fully_solved_tasks": scores["direct"]["attempt_1_task_hits"],
        "top2_fully_solved_tasks": scores["direct"]["top_2_task_hits"],
        "path": str(arm),
    }
    log(
        f"done {label}: official={result['official_points']:.3f}/30, "
        f"queries={result['top1_query_hits']}/50 top1, "
        f"{result['top2_query_hits']}/50 top2"
    )
    return result


def write_ledger(results: list[dict[str, Any]], status: str) -> None:
    payload = {
        "status": status,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "baseline": BASELINE,
        "results": results,
        "selection_note": (
            "The initial g5 curve was fixed before observing its results. Later upper "
            "and smaller-group arms use explicit score gates on this same holdout; "
            "treat them as exploratory selection, not disjoint confirmation."
        ),
    }
    write_json(RUN_ROOT / "frontier_ledger.json", payload)
    lines = [
        "# W1280 1.6M nested group-size / TTT-exposure frontier",
        "",
        "All new arms reuse exact frozen task rows from the established g15/3500 run.",
        "Official points are top-2 ARC task-macro points out of 30.",
        "",
        "| phase | group | cohorts | steps/cohort | total updates | official /30 | q top1 | q top2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| existing | 15 | 2 | 3500 | 7000 | {BASELINE['official_points']:.3f} "
            "| 8/50 | 8/50 |"
        ),
    ]
    for row in results:
        lines.append(
            f"| {row['phase']} | {row['group_size']} | {row['cohort_count']} | "
            f"{row['steps_per_cohort']} | {row['total_updates']} | "
            f"{row['official_points']:.3f} | {row['top1_query_hits']}/50 | "
            f"{row['top2_query_hits']}/50 |"
        )
    (RUN_ROOT / "frontier_ledger.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_preflight() -> None:
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("W1280 1.6M checkpoint hash mismatch")
    required = [
        FROZEN_RUN / "output" / "run_report.json",
        FROZEN_RUN / "official_score.json",
        FROZEN_RUN.parent / "suites" / "g15_3500" / "challenges.json",
        FROZEN_RUN.parent / "suites" / "g15_3500" / "solutions.json",
        RUNNER,
        SCORER,
        PYTHON,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing frontier inputs: {missing}")
    for (cohort_index, kind), expected in EXPECTED_FROZEN_TREE_SHA256.items():
        frozen = (
            FROZEN_RUN
            / "output"
            / "cohorts"
            / f"cohort_{cohort_index:04d}"
            / "data"
            / kind
        )
        actual = sha256_tree(frozen)
        if actual != expected:
            raise ValueError(
                f"frozen cohort tree hash mismatch for cohort {cohort_index} {kind}: "
                f"{actual} != {expected}"
            )
    all_arms = (*COMPLETED_ARMS, *CONTINUATION_ARMS)
    for group_size in sorted({group for group, _, _ in all_arms}):
        planned_groups(group_size)


def main() -> int:
    validate_preflight()
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = RUN_ROOT / "launcher.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"another frontier process holds {lock_path}")
        return 0
    # A prior COMPLETE marker describes only the earlier g5 curve. Remove this
    # one exact generated marker while the continuation is active so monitors
    # cannot mistake an in-progress extension for a completed frontier.
    (RUN_ROOT / "COMPLETE").unlink(missing_ok=True)
    results: list[dict[str, Any]] = []
    write_ledger(results, "running_small_group_upper_frontier")
    for group_size, steps, phase in (*COMPLETED_ARMS, *CONTINUATION_ARMS):
        results.append(run_arm(group_size, steps, phase=phase))
        write_ledger(results, "running_small_group_upper_frontier")

    def result_for(group_size: int, steps: int) -> dict[str, Any]:
        return next(
            row
            for row in results
            if row["group_size"] == group_size and row["steps_per_cohort"] == steps
        )

    # Continue upward only while g5/3500 remains competitive. Once two upper
    # points are clearly below the 5.0/30 g5/2333 winner, the peak is bracketed.
    g5_best = result_for(5, 2333)["official_points"]
    g5_2750 = result_for(5, 2750)["official_points"]
    g5_3500 = result_for(5, 3500)["official_points"]
    if g5_3500 >= g5_best - 0.5 or g5_3500 >= g5_2750:
        for steps in (4500, 5500, 6500):
            row = run_arm(5, steps, phase="conditional_g5_upper_extension")
            results.append(row)
            write_ledger(results, "running_small_group_upper_frontier")
            previous = result_for(5, 3500 if steps == 4500 else steps - 1000)
            if row["official_points"] < g5_best and previous["official_points"] < g5_best:
                break

    # If an equally-computed smaller group is at least as good as the prior
    # g15/3500 control, give it one higher-exposure point. Continue once more
    # only when that first extension improves.
    for group_size, base_steps, extended_steps, final_steps in (
        (3, 1400, 1750, 2100),
        (1, 467, 600, 750),
    ):
        base = result_for(group_size, base_steps)
        if base["official_points"] < BASELINE["official_points"]:
            continue
        extended = run_arm(
            group_size, extended_steps, phase="conditional_smaller_group_exposure"
        )
        results.append(extended)
        write_ledger(results, "running_small_group_upper_frontier")
        if extended["official_points"] > base["official_points"]:
            results.append(
                run_arm(
                    group_size,
                    final_steps,
                    phase="conditional_smaller_group_exposure",
                )
            )
            write_ledger(results, "running_small_group_upper_frontier")

    write_ledger(results, "complete")
    (RUN_ROOT / "COMPLETE").touch()
    log("nested group-size / exposure frontier complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
