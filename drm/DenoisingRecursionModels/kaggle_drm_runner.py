#!/usr/bin/env python3
"""Run DRM full-weight TTT and AIRV as deadline-safe L4 task cohorts.

Each cohort starts from the same pretrained checkpoint, adapts independently,
and owns complete parent ARC tasks.  Cohort submissions are merged atomically;
unfinished tasks retain a valid copy-input fallback so Kaggle always receives
all challenge IDs and query rows.

TTT supports two explicit sampling contracts. ``materialized_epochs`` replays
an offline transformed-view reservoir by parent-task epochs. The optional
``online_complete_puzzles`` mode instead consumes an exact optimizer-step
budget while drawing fresh augmentations and packing complete support groups.
AIRV compute is always expressed as reversible augmentations per query item.

``group-size=all`` preserves the DRM paper's whole-suite grouping semantics.
Smaller groups are an explicit task-parallel approximation that trades shared
transductive adaptation for L4x4 throughput.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from dataset.build_arc_submission_dataset import build_submission_dataset
from drm_runtime_retention import cleanup_completed_cohort_storage


TRUEISH = {"1", "true", "t", "yes", "y", "on"}
FALSEISH = {"0", "false", "f", "no", "n", "off"}
OOM_MARKERS = (
    "cuda out of memory",
    "torch.outofmemoryerror",
    "outofmemoryerror",
    "out of memory",
    "cublas_status_alloc_failed",
    "hip out of memory",
    "bad_alloc",
    "std::bad_alloc",
)
DEFAULT_COMPETITION_SLUG = "arc-prize-2026-arc-agi-2"
# Auto mode should create one shared adaptation cohort per GPU.  This lets
# each worker use its batch across the complete task group for both TTT and
# AIRV, rather than serializing small per-task cohorts in two waves.
DEFAULT_AUTO_COHORTS_PER_GPU = 1
STAGE_ATTEMPT_STATE_FILENAME = "runner_stage_attempt.json"
# Measured DRM L4 runs put one AIRV forward view at roughly nine times
# the wall cost of one TTT support row (the latter is amortized over a batch).
DEFAULT_AIRV_RELATIVE_COST = 9
# Conservative planning rates for the width-2048 submission. Live heartbeats
# replace these assumptions once worker logs contain progress records.
PLANNING_TTT_SECONDS_PER_STEP = 2.5
PLANNING_AIRV_VIEWS_PER_SECOND = 1.1


@dataclass(frozen=True)
class Cohort:
    index: int
    task_ids: tuple[str, ...]
    root: Path
    airv_task_ids: tuple[str, ...] | None = None

    @property
    def label(self) -> str:
        return f"cohort_{self.index:04d}"

    @property
    def eval_task_ids(self) -> tuple[str, ...]:
        """Parent tasks that need AIRV answers. Defaults to the TTT group."""
        if self.airv_task_ids is None:
            return self.task_ids
        return self.airv_task_ids


@dataclass(frozen=True)
class CohortDataPaths:
    ttt: Path
    airv: Path


@dataclass(frozen=True)
class CommandProgress:
    """Describe progress records emitted by a worker subprocess."""

    kind: str
    total_units: int
    unit_name: str
    total_views: int | None = None


@dataclass(frozen=True)
class ProgressSnapshot:
    completed_units: int
    total_units: int
    baseline_units: int = 0
    completed_views: int | None = None
    total_views: int | None = None


class CommandFailure(RuntimeError):
    def __init__(self, message: str, *, returncode: int, log_path: Path):
        super().__init__(message)
        self.returncode = returncode
        self.log_path = log_path


class DeadlineReached(RuntimeError):
    pass


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or not value.strip() else value.strip()


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in TRUEISH:
        return True
    if normalized in FALSEISH:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def is_competition_rerun() -> bool:
    return _env_flag("KAGGLE_IS_COMPETITION_RERUN", False)


def resolve_challenges_path(explicit: Path | None) -> Path:
    """Select the hidden challenge file only in a competition rerun."""
    rerun = is_competition_rerun()

    def validate_override(path: Path) -> Path:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if rerun and resolved.name != "arc-agi_test_challenges.json":
            raise ValueError(
                "A competition rerun may only use arc-agi_test_challenges.json; "
                f"got {resolved}"
            )
        return resolved

    if explicit is not None:
        return validate_override(explicit)

    override = os.getenv("DRM_CHALLENGES_PATH", "").strip()
    if override:
        return validate_override(Path(override))

    filename = (
        "arc-agi_test_challenges.json"
        if rerun
        else "arc-agi_evaluation_challenges.json"
    )
    candidates = (
        Path("/kaggle/input") / DEFAULT_COMPETITION_SLUG / filename,
        Path("/kaggle/input/competitions") / DEFAULT_COMPETITION_SLUG / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {filename}; checked: {[str(path) for path in candidates]}"
    )


def resolve_solutions_path(
    challenges_path: Path,
    explicit: Path | None,
    *,
    competition_rerun: bool,
) -> Path | None:
    """Resolve visible ground truth without ever consulting it in a hidden rerun."""
    if competition_rerun:
        return None
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        return resolved

    challenge_name = challenges_path.name
    suffix = "_challenges.json"
    if not challenge_name.endswith(suffix):
        return None
    inferred = challenges_path.with_name(
        challenge_name.removesuffix(suffix) + "_solutions.json"
    )
    return inferred.resolve() if inferred.is_file() else None


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(payload: Mapping[str, Any]) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _runtime_source_sha256(root: Path) -> str:
    """Fingerprint the code/config that can change adaptation predictions."""
    digest = hashlib.sha256()
    roots = (
        root / "configs",
        root / "dataset",
        root / "diffusion",
        root / "evaluators",
        root / "models",
        root / "utils",
        root / "evaluate_checkpoint.py",
        root / "evaluate_checkpoint_ensemble.py",
        root / "finetune_checkpoint.py",
        root / "kaggle_drm_runner.py",
        root / "drm_runtime_retention.py",
        root / "pretrain.py",
        root / "puzzle_dataset.py",
    )
    files: list[Path] = []
    for candidate in roots:
        if candidate.is_file():
            files.append(candidate)
        elif candidate.is_dir():
            files.extend(
                path
                for path in candidate.rglob("*")
                if path.is_file()
                and path.suffix in {".py", ".yaml", ".yml"}
                and "__pycache__" not in path.parts
            )
    for path in sorted(set(files)):
        relative = path.resolve().relative_to(root.resolve())
        digest.update(str(relative).encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _cohort_run_spec(
    cohort: Cohort,
    *,
    args: argparse.Namespace,
    effective_max_steps: int,
    challenge_sha256: str,
    checkpoint_sha256: str,
    runtime_sha256: str,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "challenge_sha256": challenge_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "runtime_sha256": runtime_sha256,
        "task_ids": list(cohort.task_ids),
        "airv_task_ids": list(cohort.eval_task_ids),
        "dataset": {
            "ttt_augmentation_pool_per_parent": args.ttt_num_aug,
            "airv_augmentations_per_test_item": args.airv_num_aug,
            "seed": args.seed + cohort.index,
        },
        "adaptation": {
            "config_name": args.config_name,
            "deterministic_cuda": bool(
                getattr(args, "deterministic_ttt", False)
            ),
            "deterministic_sdpa_backend": getattr(
                args, "deterministic_sdpa_backend", "flash"
            ),
            "sampling_mode": args.ttt_sampling_mode,
            "task_epochs_per_parent": (
                args.ttt_task_epochs_per_parent
                if args.ttt_sampling_mode == "materialized_epochs"
                else None
            ),
            "legacy_adapt_epochs_override": args.adapt_epochs,
            "max_steps_budget_mode": args.ttt_budget_mode,
            "effective_max_steps": effective_max_steps,
            "ema_snapshot_every": args.ema_snapshot_every,
            "ema_snapshot_steps": list(args.ema_snapshot_steps),
            "ema_rate": args.ema_rate,
            "initial_batch_size": args.ttt_batch_size,
            "gradient_accumulation_steps": args.ttt_gradient_accumulation_steps,
            "initial_optimizer_batch_size": (
                args.ttt_batch_size * args.ttt_gradient_accumulation_steps
            ),
            "support_aux": args.support_aux,
            "vicreg_weight": args.vicreg_weight,
            "lr_warmup_steps_override": args.lr_warmup_steps,
            "lr_warmup_fraction": args.lr_warmup_fraction,
            "adversarial_warmup_fraction": args.adversarial_warmup_fraction,
            "weight_noise_warmup_fraction": args.weight_noise_warmup_fraction,
            "weight_noise_anneal_start_fraction": args.weight_noise_anneal_start_fraction,
            "weight_noise_anneal_end_fraction": args.weight_noise_anneal_end_fraction,
            "vicreg_warmup_steps_override": args.vicreg_warmup_steps,
            "vicreg_warmup_fraction": args.vicreg_warmup_fraction,
            "vicreg_variance_weight": args.vicreg_variance_weight,
            "vicreg_covariance_weight": args.vicreg_covariance_weight,
            "vicreg_max_examples": args.vicreg_max_examples,
            "compile": args.compile,
            "hydra_overrides": list(args.hydra_override),
        },
        "evaluation": {
            "initial_batch_size": args.eval_batch_size,
            "seed": args.eval_seed,
        },
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _validate_grid(grid: Any, *, label: str) -> None:
    if not isinstance(grid, list) or not grid or len(grid) > 30:
        raise ValueError(f"{label} must be a non-empty grid with at most 30 rows")
    width = None
    for row in grid:
        if not isinstance(row, list) or not row or len(row) > 30:
            raise ValueError(f"{label} contains an invalid row")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError(f"{label} must be rectangular")
        if any(not isinstance(cell, int) or not 0 <= cell <= 9 for cell in row):
            raise ValueError(f"{label} contains a non-ARC color")


def fallback_submission(challenges: Mapping[str, Any]) -> dict[str, Any]:
    """Create a complete, valid baseline before any GPU work starts."""
    submission: dict[str, Any] = {}
    for task_id, task in challenges.items():
        rows = []
        for query_index, query in enumerate(task["test"]):
            grid = query["input"]
            _validate_grid(grid, label=f"{task_id}.test[{query_index}].input")
            rows.append({"attempt_1": grid, "attempt_2": grid})
        submission[task_id] = rows
    return submission


def validate_submission(
    submission: Mapping[str, Any],
    challenges: Mapping[str, Any],
    *,
    expected_task_ids: Sequence[str] | None = None,
) -> None:
    expected = list(expected_task_ids) if expected_task_ids is not None else list(challenges)
    if set(submission) != set(expected):
        missing = sorted(set(expected) - set(submission))
        extra = sorted(set(submission) - set(expected))
        raise ValueError(f"submission task mismatch: missing={missing[:5]} extra={extra[:5]}")
    for task_id in expected:
        rows = submission[task_id]
        query_count = len(challenges[task_id]["test"])
        if not isinstance(rows, list) or len(rows) != query_count:
            raise ValueError(
                f"{task_id} has {len(rows) if isinstance(rows, list) else 'invalid'} "
                f"submission rows, expected {query_count}"
            )
        for row_index, row in enumerate(rows):
            if not isinstance(row, dict) or set(row) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"{task_id}[{row_index}] must contain two attempts")
            for attempt in ("attempt_1", "attempt_2"):
                _validate_grid(row[attempt], label=f"{task_id}[{row_index}].{attempt}")


def score_submission(
    submission: Mapping[str, Any],
    solutions: Mapping[str, Any],
) -> dict[str, Any]:
    """Score exact ARC grids at both query and whole-parent-task levels."""
    if set(submission) != set(solutions):
        missing = sorted(set(submission) - set(solutions))
        extra = sorted(set(solutions) - set(submission))
        raise ValueError(
            f"submission/solution task mismatch: missing_solutions={missing[:5]} "
            f"extra_solutions={extra[:5]}"
        )

    attempt_1_query_hits = 0
    top_2_query_hits = 0
    attempt_1_task_hits = 0
    top_2_task_hits = 0
    query_count = 0
    task_results: dict[str, Any] = {}
    for task_id, predicted_rows in submission.items():
        expected_rows = solutions[task_id]
        if not isinstance(expected_rows, list) or len(predicted_rows) != len(expected_rows):
            raise ValueError(
                f"{task_id} solution rows must match the {len(predicted_rows)} submission rows"
            )
        attempt_1_hits: list[bool] = []
        top_2_hits: list[bool] = []
        for row_index, (predicted, expected) in enumerate(
            zip(predicted_rows, expected_rows, strict=True)
        ):
            _validate_grid(expected, label=f"{task_id}.solution[{row_index}]")
            attempt_1_hit = predicted["attempt_1"] == expected
            top_2_hit = attempt_1_hit or predicted["attempt_2"] == expected
            attempt_1_hits.append(attempt_1_hit)
            top_2_hits.append(top_2_hit)
            attempt_1_query_hits += int(attempt_1_hit)
            top_2_query_hits += int(top_2_hit)
            query_count += 1

        attempt_1_task_solved = all(attempt_1_hits)
        top_2_task_solved = all(top_2_hits)
        attempt_1_task_hits += int(attempt_1_task_solved)
        top_2_task_hits += int(top_2_task_solved)
        task_results[task_id] = {
            "query_count": len(expected_rows),
            "attempt_1_query_hits": attempt_1_hits,
            "top_2_query_hits": top_2_hits,
            "attempt_1_task_solved": attempt_1_task_solved,
            "top_2_task_solved": top_2_task_solved,
        }

    task_count = len(task_results)
    if not task_count or not query_count:
        raise ValueError("solutions must contain at least one task and query row")
    return {
        "status": "scored",
        "task_count": task_count,
        "query_count": query_count,
        "attempt_1_query_hits": attempt_1_query_hits,
        "attempt_1_query_accuracy": attempt_1_query_hits / query_count,
        "top_2_query_hits": top_2_query_hits,
        "top_2_query_accuracy": top_2_query_hits / query_count,
        "attempt_1_task_hits": attempt_1_task_hits,
        "attempt_1_task_accuracy": attempt_1_task_hits / task_count,
        "top_2_task_hits": top_2_task_hits,
        "top_2_task_accuracy": top_2_task_hits / task_count,
        "task_results": task_results,
    }


def repair_submission(
    submission: Any,
    challenges: Mapping[str, Any],
    *,
    expected_task_ids: Sequence[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Repair malformed evaluator rows without discarding a whole cohort.

    AIRV can occasionally rank an empty or otherwise invalid decoded grid in
    one of the two submission slots.  The competition artifact must remain
    valid, but replacing every task in that GPU cohort with the input-copy
    baseline loses all of the other completed predictions.  Promote the valid
    sibling attempt when possible and fall back to the query input only when
    neither decoded attempt is usable.
    """

    expected = list(expected_task_ids) if expected_task_ids is not None else list(challenges)
    source = submission if isinstance(submission, Mapping) else {}
    repaired: dict[str, Any] = {}
    repaired_tasks: set[str] = set()
    repaired_query_count = 0
    repaired_attempt_count = 0
    copied_sibling_attempt_count = 0
    fallback_attempt_count = 0
    missing_task_count = 0
    extra_task_count = len(set(source) - set(expected))

    for task_id in expected:
        task_rows = source.get(task_id)
        if not isinstance(task_rows, list):
            task_rows = []
            missing_task_count += 1
        output_rows: list[dict[str, Any]] = []
        for row_index, query in enumerate(challenges[task_id]["test"]):
            fallback_grid = query["input"]
            candidate_row = task_rows[row_index] if row_index < len(task_rows) else None
            attempts = candidate_row if isinstance(candidate_row, Mapping) else {}
            valid: dict[str, Any] = {}
            invalid_attempts: list[str] = []
            for attempt in ("attempt_1", "attempt_2"):
                grid = attempts.get(attempt)
                try:
                    _validate_grid(grid, label=f"{task_id}[{row_index}].{attempt}")
                except ValueError:
                    invalid_attempts.append(attempt)
                else:
                    valid[attempt] = grid

            if invalid_attempts:
                repaired_tasks.add(task_id)
                repaired_query_count += 1
                repaired_attempt_count += len(invalid_attempts)
                originally_valid = dict(valid)
                for attempt in invalid_attempts:
                    sibling = "attempt_2" if attempt == "attempt_1" else "attempt_1"
                    if sibling in originally_valid:
                        valid[attempt] = originally_valid[sibling]
                        copied_sibling_attempt_count += 1
                    else:
                        valid[attempt] = fallback_grid
                        fallback_attempt_count += 1
            output_rows.append(
                {
                    "attempt_1": valid["attempt_1"],
                    "attempt_2": valid["attempt_2"],
                }
            )
        if len(task_rows) != len(output_rows):
            repaired_tasks.add(task_id)
        repaired[task_id] = output_rows

    validate_submission(repaired, challenges, expected_task_ids=expected)
    report = {
        "status": "repaired" if repaired_tasks or extra_task_count else "clean",
        "repaired_task_count": len(repaired_tasks),
        "repaired_query_count": repaired_query_count,
        "repaired_attempt_count": repaired_attempt_count,
        "copied_sibling_attempt_count": copied_sibling_attempt_count,
        "fallback_attempt_count": fallback_attempt_count,
        "missing_task_count": missing_task_count,
        "extra_task_count": extra_task_count,
    }
    return repaired, report


def parse_group_size(
    value: str,
    *,
    task_count: int,
    gpu_count: int,
    auto_cohorts_per_gpu: int = DEFAULT_AUTO_COHORTS_PER_GPU,
    max_group_size: int = 0,
) -> int:
    normalized = value.strip().lower()
    if normalized in {"all", "0"}:
        size = task_count
    elif normalized == "auto":
        target_cohorts = max(
            1,
            min(gpu_count, task_count) * max(1, auto_cohorts_per_gpu),
        )
        size = max(1, math.ceil(task_count / target_cohorts))
    else:
        try:
            parsed = int(normalized)
        except ValueError as exc:
            raise ValueError("group size must be 'auto', 'all', 0, or a positive integer") from exc
        if parsed <= 0:
            raise ValueError("group size must be positive (or use 0/all)")
        size = min(parsed, task_count)
    if max_group_size > 0:
        size = min(size, max_group_size, task_count)
    return max(1, size)


def partition_task_ids(task_ids: Sequence[str], group_size: int) -> list[tuple[str, ...]]:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    return [
        tuple(task_ids[start : start + group_size])
        for start in range(0, len(task_ids), group_size)
    ]


def parse_task_id_list(raw: str | None) -> tuple[str, ...] | None:
    """Parse a comma/whitespace task-id list. Empty input means no restriction."""
    if raw is None:
        return None
    parts = tuple(part for part in str(raw).replace(",", " ").split() if part)
    return parts or None


def resolve_cohort_airv_task_ids(
    cohort_task_ids: Sequence[str],
    requested: Sequence[str] | None,
    *,
    available: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Restrict AIRV to requested parents that belong to this TTT cohort."""
    if requested is None:
        return tuple(cohort_task_ids)
    known = set(available) if available is not None else set(cohort_task_ids)
    unknown = [task_id for task_id in requested if task_id not in known]
    if unknown:
        raise ValueError(f"AIRV task ids not in the challenge file: {unknown[:5]}")
    wanted = set(requested)
    return tuple(task_id for task_id in cohort_task_ids if task_id in wanted)


def partition_balanced_task_ids(
    challenges: Mapping[str, Any],
    group_size: int,
    *,
    ttt_task_epochs_per_parent: int,
    airv_augmentations_per_test_item: int,
    airv_relative_cost: int = DEFAULT_AIRV_RELATIVE_COST,
) -> list[tuple[str, ...]]:
    """LPT-pack whole parent tasks while keeping every cohort size bounded."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if not challenges:
        return []
    cohort_count = math.ceil(len(challenges) / group_size)
    bins: list[list[str]] = [[] for _ in range(cohort_count)]
    weights = [0 for _ in range(cohort_count)]
    order_index = {task_id: index for index, task_id in enumerate(challenges)}

    def task_weight(task_id: str) -> int:
        task = challenges[task_id]
        ttt_rows = ttt_task_epochs_per_parent * len(task["train"])
        airv_rows = (airv_augmentations_per_test_item + 1) * len(task["test"])
        return ttt_rows + airv_relative_cost * airv_rows

    ordered = sorted(
        challenges,
        key=lambda task_id: (task_weight(task_id), -order_index[task_id]),
        reverse=True,
    )
    for task_id in ordered:
        candidates = [
            index for index, task_ids in enumerate(bins) if len(task_ids) < group_size
        ]
        target = min(candidates, key=lambda index: (weights[index], len(bins[index]), index))
        bins[target].append(task_id)
        weights[target] += task_weight(task_id)
    return [tuple(task_ids) for task_ids in bins if task_ids]


def _estimate_run_plan(
    challenges: Mapping[str, Any],
    cohorts: Sequence[Cohort],
    *,
    gpu_count: int,
    ttt_task_epochs_per_parent: int,
    ttt_batch_size: int,
    airv_augmentations_per_test_item: int,
    cohort_max_steps: Mapping[str, int],
    ema_snapshot_every: int = 0,
    ttt_sampling_mode: str = "materialized_epochs",
) -> dict[str, Any]:
    """Estimate the fixed-queue critical path from conservative L4 rates."""
    if gpu_count <= 0 or ttt_task_epochs_per_parent <= 0 or ttt_batch_size <= 0:
        raise ValueError("run-plan GPU, epoch, and batch values must be positive")
    if airv_augmentations_per_test_item < 0:
        raise ValueError("AIRV augmentations must be non-negative")
    if ema_snapshot_every < 0:
        raise ValueError("EMA snapshot interval must be non-negative")
    if ttt_sampling_mode not in {
        "materialized_epochs",
        "online_complete_puzzles",
    }:
        raise ValueError(f"unsupported TTT sampling mode: {ttt_sampling_mode}")

    workers = [
        {"seconds": 0.0, "ttt_seconds": 0.0, "airv_seconds": 0.0}
        for _ in range(gpu_count)
    ]
    cohort_estimates: list[dict[str, Any]] = []
    for cohort in cohorts:
        support_pairs = sum(
            len(challenges[task_id]["train"]) for task_id in cohort.task_ids
        )
        test_items = sum(
            len(challenges[task_id]["test"]) for task_id in cohort.eval_task_ids
        )
        max_steps = int(cohort_max_steps.get(cohort.label, 0))
        if ttt_sampling_mode == "online_complete_puzzles":
            if max_steps <= 0:
                raise ValueError(
                    "online complete-puzzle TTT requires a positive step budget"
                )
            ttt_steps = max_steps
        else:
            ttt_steps = max(
                1,
                int(
                    ttt_task_epochs_per_parent
                    * support_pairs
                    / ttt_batch_size
                ),
            )
            if max_steps > 0:
                ttt_steps = min(ttt_steps, max_steps)
        airv_checkpoint_count = (
            math.ceil(ttt_steps / ema_snapshot_every)
            if ema_snapshot_every > 0
            else 1
        )
        airv_views = (
            (airv_augmentations_per_test_item + 1)
            * test_items
            * airv_checkpoint_count
        )
        ttt_seconds = ttt_steps * PLANNING_TTT_SECONDS_PER_STEP
        airv_seconds = airv_views / PLANNING_AIRV_VIEWS_PER_SECOND
        estimate = {
            "cohort": cohort.label,
            "task_count": len(cohort.task_ids),
            "support_pair_count": support_pairs,
            "test_item_count": test_items,
            "ttt_steps": ttt_steps,
            "airv_checkpoint_count_estimate": airv_checkpoint_count,
            "airv_views_upper_bound": airv_views,
            "ttt_seconds": ttt_seconds,
            "airv_seconds": airv_seconds,
            "seconds": ttt_seconds + airv_seconds,
        }
        cohort_estimates.append(estimate)

        # Workers pull the next queued cohort as soon as they become free. A
        # list schedule over the estimated durations mirrors that queue.
        worker_index = min(
            range(gpu_count), key=lambda index: (workers[index]["seconds"], index)
        )
        workers[worker_index]["seconds"] += estimate["seconds"]
        workers[worker_index]["ttt_seconds"] += ttt_seconds
        workers[worker_index]["airv_seconds"] += airv_seconds

    critical_worker = max(
        range(gpu_count), key=lambda index: workers[index]["seconds"]
    )
    critical = workers[critical_worker]
    return {
        "model": "width2048_l4_conservative_planning_rates",
        "ttt_sampling_mode": ttt_sampling_mode,
        "ttt_seconds_per_step": PLANNING_TTT_SECONDS_PER_STEP,
        "airv_views_per_second": PLANNING_AIRV_VIEWS_PER_SECOND,
        "cohort_count": len(cohorts),
        "wave_count": math.ceil(len(cohorts) / gpu_count),
        "total_ttt_steps": sum(item["ttt_steps"] for item in cohort_estimates),
        "total_airv_views_upper_bound": sum(
            item["airv_views_upper_bound"] for item in cohort_estimates
        ),
        "critical_path_seconds": critical["seconds"],
        "critical_path_ttt_seconds": critical["ttt_seconds"],
        "critical_path_airv_seconds": critical["airv_seconds"],
        "cohorts": cohort_estimates,
    }


def resolve_cohort_max_steps(
    base_max_steps: int,
    *,
    cohort_task_count: int,
    reference_group_size: int,
    budget_mode: str,
) -> int:
    """Keep per-task update exposure stable when cohort size changes."""
    if base_max_steps <= 0:
        return 0
    if budget_mode == "per-cohort":
        return base_max_steps
    if budget_mode != "per-task":
        raise ValueError(f"Unknown TTT budget mode: {budget_mode}")
    if cohort_task_count <= 0 or reference_group_size <= 0:
        raise ValueError("TTT task counts must be positive")
    return max(
        1,
        math.ceil(base_max_steps * cohort_task_count / reference_group_size),
    )


def _owned_reset(path: Path, owner: Path) -> None:
    resolved = path.resolve()
    resolved.relative_to(owner.resolve())
    if resolved == owner.resolve():
        raise ValueError("refusing to reset the cohort root itself")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def _log_contains_oom(path: Path) -> bool:
    if not path.is_file():
        return False
    tail = path.read_text(encoding="utf-8", errors="ignore")[-200_000:].lower()
    return any(marker in tail for marker in OOM_MARKERS)


def _remaining_seconds(deadline: float | None) -> float:
    return math.inf if deadline is None else deadline - time.monotonic()


_TTT_START_RE = re.compile(r"\[finetune\].*fresh_step=(\d+).*target_steps=(\d+)")
_TTT_STEP_RE = re.compile(r"\[finetune\].*\bstep=(\d+)/(\d+)")
_AIRV_COMPLETED_RE = re.compile(
    r"\[eval\]\s+completed test batch\s+(\d+)/(\d+)\s+\|\s+views=(\d+)/(\d+)"
)


def _progress_snapshot(log_path: Path, progress: CommandProgress) -> ProgressSnapshot:
    """Extract the latest stage progress from the subprocess's durable log."""
    if progress.total_units <= 0:
        raise ValueError("progress total_units must be positive")
    if not log_path.is_file():
        return ProgressSnapshot(0, progress.total_units)
    contents = log_path.read_text(encoding="utf-8", errors="ignore")
    if progress.kind == "ttt":
        start_matches = list(_TTT_START_RE.finditer(contents))
        baseline = int(start_matches[-1].group(1)) if start_matches else 0
        step_matches = list(_TTT_STEP_RE.finditer(contents))
        completed = int(step_matches[-1].group(1)) if step_matches else baseline
        emitted_total = (
            int(step_matches[-1].group(2))
            if step_matches
            else int(start_matches[-1].group(2))
            if start_matches
            else progress.total_units
        )
        total = max(progress.total_units, emitted_total)
        return ProgressSnapshot(
            min(max(baseline, completed), total),
            total,
            min(baseline, total),
        )
    if progress.kind == "airv":
        matches = list(_AIRV_COMPLETED_RE.finditer(contents))
        # Ensemble evaluation resets its local counters for each checkpoint.
        # Sum each completed record's batch/view delta across all checkpoints.
        completed = len(matches)
        completed_views = sum(
            int(match.group(3))
            - (
                int(matches[index - 1].group(3))
                if index > 0 and int(match.group(1)) > 1
                else 0
            )
            for index, match in enumerate(matches)
        )
        return ProgressSnapshot(
            min(completed, progress.total_units),
            progress.total_units,
            completed_views=min(
                completed_views,
                progress.total_views
                if progress.total_views is not None
                else completed_views,
            ),
            total_views=progress.total_views,
        )
    raise ValueError(f"unsupported command progress kind: {progress.kind!r}")


def _format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unlimited"
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _progress_message(
    *,
    label: str,
    progress: CommandProgress,
    snapshot: ProgressSnapshot,
    elapsed_seconds: float,
    deadline_seconds: float,
) -> str:
    completed = snapshot.completed_units
    total = snapshot.total_units
    percentage = 100.0 * completed / total
    if snapshot.completed_views is not None and snapshot.total_views is not None:
        work_done = snapshot.completed_views
        work_total = snapshot.total_views
        rate_unit = "views"
    else:
        work_done = completed - snapshot.baseline_units
        work_total = total - snapshot.baseline_units
        rate_unit = progress.unit_name
    if work_done > 0 and elapsed_seconds > 0:
        rate = work_done / elapsed_seconds
        eta = max(0.0, work_total - work_done) / rate
        rate_text = f"{rate:.3g} {rate_unit}/s"
        eta_text = _format_duration(eta)
    else:
        rate_text = "calibrating"
        eta_text = "pending"
    views_text = ""
    if snapshot.completed_views is not None and snapshot.total_views is not None:
        views_text = f"; views={snapshot.completed_views}/{snapshot.total_views}"
    return (
        f"[{label}] progress={completed}/{total} {progress.unit_name} "
        f"({percentage:.1f}%){views_text}; elapsed={_format_duration(elapsed_seconds)}; "
        f"rate={rate_text}; stage_ETA={eta_text}; "
        f"deadline_left={_format_duration(deadline_seconds)}"
    )


def _estimated_eval_batches(
    *, data_path: Path, batch_size: int, checkpoint_count: int = 1
) -> int:
    """Return exact evaluator batch count from the realized AIRV dataset."""
    if batch_size <= 0 or checkpoint_count <= 0:
        raise ValueError("batch size and checkpoint count must be positive")
    total_examples = _eval_example_count(data_path)
    return math.ceil(total_examples / batch_size) * checkpoint_count


def _eval_example_count(data_path: Path) -> int:
    metadata = _read_json(data_path / "test" / "dataset.json")
    total_examples = round(
        float(metadata["total_puzzles"]) * float(metadata["mean_puzzle_examples"])
    )
    if total_examples <= 0:
        raise ValueError(f"dataset has no AIRV examples: {data_path}")
    return total_examples


def detect_gpu_count() -> int:
    """Count visible GPUs without importing Torch in the coordinator."""
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible == "-1":
        return 0
    if visible:
        entries = [item for item in visible.split(",") if item.strip()]
        if entries:
            return len(entries)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return 0
    return len([line for line in result.stdout.splitlines() if line.strip()])


def _terminate_process_group(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_logged_command(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log_path: Path,
    deadline: float | None,
    deadline_buffer_seconds: int,
    label: str,
    progress: CommandProgress | None = None,
    progress_interval_seconds: int = 120,
) -> None:
    if _remaining_seconds(deadline) <= deadline_buffer_seconds:
        raise DeadlineReached(f"deadline guard prevented starting {label}")
    if progress_interval_seconds <= 0:
        raise ValueError("progress interval must be positive")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    expected = (
        f"; expected={progress.total_units} {progress.unit_name}"
        + (
            f" / {progress.total_views} views"
            if progress.total_views is not None
            else ""
        )
        if progress is not None
        else ""
    )
    print(f"[{label}] starting{expected}; log={log_path}", flush=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=dict(env),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        next_heartbeat = time.monotonic() + progress_interval_seconds
        while process.poll() is None:
            if _remaining_seconds(deadline) <= deadline_buffer_seconds:
                _terminate_process_group(process)
                raise DeadlineReached(f"deadline stopped {label}; see {log_path}")
            now = time.monotonic()
            if now >= next_heartbeat:
                if progress is None:
                    print(
                        f"[{label}] still running; "
                        f"elapsed={_format_duration(now - started)}; "
                        f"deadline_left={_format_duration(_remaining_seconds(deadline))}",
                        flush=True,
                    )
                else:
                    snapshot = _progress_snapshot(log_path, progress)
                    print(
                        _progress_message(
                            label=label,
                            progress=progress,
                            snapshot=snapshot,
                            elapsed_seconds=now - started,
                            deadline_seconds=_remaining_seconds(deadline),
                        ),
                        flush=True,
                    )
                next_heartbeat = now + progress_interval_seconds
            time.sleep(1)
    if process.returncode:
        raise CommandFailure(
            f"{label} failed with exit code {process.returncode}; see {log_path}",
            returncode=int(process.returncode),
            log_path=log_path,
        )
    elapsed = time.monotonic() - started
    if progress is not None:
        snapshot = _progress_snapshot(log_path, progress)
        print(
            _progress_message(
                label=label,
                progress=progress,
                snapshot=snapshot,
                elapsed_seconds=elapsed,
                deadline_seconds=_remaining_seconds(deadline),
            ),
            flush=True,
        )
    print(f"[{label}] complete in {_format_duration(elapsed)}", flush=True)


def _resolve_adapt_epochs(value: str, *, data_path: Path, batch_size: int, max_steps: int) -> int:
    if value.strip().lower() != "auto":
        epochs = int(value)
        if epochs <= 0:
            raise ValueError("adapt epochs must be positive")
        return epochs
    if max_steps <= 0:
        raise ValueError("adapt-epochs=auto requires a positive TTT max-steps")
    metadata = _read_json(data_path / "train" / "dataset.json")
    examples_per_epoch = float(metadata["total_groups"]) * float(
        metadata["mean_puzzle_examples"]
    )
    if examples_per_epoch <= 0:
        raise ValueError(f"dataset has no TTT examples: {data_path}")
    # One extra epoch protects against floating-point truncation in the shared
    # trainer's integer step estimate.
    return max(1, math.ceil(max_steps * batch_size / examples_per_epoch) + 1)


def _estimated_optimizer_steps(
    *,
    data_path: Path,
    adapt_epochs: int,
    batch_size: int,
    max_steps: int,
) -> int:
    """Mirror the trainer's schedule estimate for one cohort and batch size."""
    if adapt_epochs <= 0 or batch_size <= 0:
        raise ValueError("adapt epochs and batch size must be positive")
    metadata = _read_json(data_path / "train" / "dataset.json")
    estimated = int(
        adapt_epochs
        * float(metadata["total_groups"])
        * float(metadata["mean_puzzle_examples"])
        / batch_size
    )
    if max_steps > 0:
        estimated = min(estimated, max_steps)
    return max(1, estimated)


def _adaptation_budget_arguments(
    args: argparse.Namespace,
    *,
    effective_max_steps: int,
    adapt_epochs: int | None,
) -> list[str]:
    if args.ttt_sampling_mode == "online_complete_puzzles":
        if adapt_epochs is not None or args.adapt_epochs is not None:
            raise ValueError(
                "online complete-puzzle TTT is incompatible with adapt-epochs"
            )
        if args.ttt_num_aug != 0:
            raise ValueError(
                "online complete-puzzle TTT requires --ttt-num-aug=0"
            )
        if effective_max_steps <= 0:
            raise ValueError(
                "online complete-puzzle TTT requires a positive max-step budget"
            )
        return ["--online-steps", str(effective_max_steps)]
    if args.ttt_sampling_mode != "materialized_epochs":
        raise ValueError(f"unsupported TTT sampling mode: {args.ttt_sampling_mode}")
    if adapt_epochs is None:
        raise ValueError("materialized-epoch TTT requires adapt epochs")
    arguments = ["--adapt-epochs", str(adapt_epochs)]
    if effective_max_steps > 0:
        arguments.extend(["--max-steps", str(effective_max_steps)])
    return arguments


def _adapt_resume_arguments(resume_enabled: bool, adapt_dir: Path) -> list[str]:
    return (
        ["--resume"]
        if resume_enabled
        and (adapt_dir / "latest_training_state.json").is_file()
        else []
    )


def _resolve_warmup_steps(
    *,
    total_steps: int,
    absolute_steps: int | None,
    fraction: float,
) -> int:
    if total_steps <= 0:
        raise ValueError("total steps must be positive")
    if absolute_steps is not None:
        return min(total_steps, max(0, absolute_steps))
    if not 0 <= fraction <= 1:
        raise ValueError("warmup fraction must be between zero and one")
    return min(total_steps, max(0, round(total_steps * fraction)))


def _latest_adapted_checkpoint(adapt_dir: Path) -> Path | None:
    metadata_path = adapt_dir / "latest_checkpoint.json"
    if not metadata_path.is_file():
        return None
    metadata = _read_json(metadata_path)
    if not isinstance(metadata, Mapping) or metadata.get("is_final") is not True:
        return None
    checkpoint = adapt_dir / str(metadata["checkpoint"])
    return checkpoint.resolve() if checkpoint.is_file() else None


def _resume_ttt_batch_size(adapt_dir: Path, configured_batch_size: int) -> int:
    """Recover the exact batch that produced an interrupted TTT state."""
    recovery_metadata = adapt_dir / "latest_training_state.json"
    if not recovery_metadata.is_file():
        return configured_batch_size

    attempt_path = adapt_dir / STAGE_ATTEMPT_STATE_FILENAME
    if not attempt_path.is_file():
        raise RuntimeError(
            "Cannot safely resume TTT: recovery state exists without runner stage metadata"
        )
    attempt = _read_json(attempt_path)
    batch_size = attempt.get("batch_size") if isinstance(attempt, Mapping) else None
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
        or batch_size > configured_batch_size
        or attempt.get("stage") != "ttt"
    ):
        raise RuntimeError(f"Invalid TTT runner stage metadata in {attempt_path}")
    return batch_size


def _adapted_checkpoint_sequence(
    adapt_dir: Path,
    final_checkpoint: Path,
) -> list[Path]:
    """Return chronological EMA snapshots, always ending with the final one."""
    candidates: list[Path] = []
    report_path = adapt_dir / "finetune_report.json"
    if report_path.is_file():
        report = _read_json(report_path)
        snapshots = report.get("adaptation", {}).get("snapshots", [])
        if isinstance(snapshots, list):
            for snapshot in snapshots:
                if not isinstance(snapshot, Mapping):
                    continue
                value = snapshot.get("checkpoint")
                if not isinstance(value, str):
                    continue
                path = Path(value)
                if not path.is_absolute():
                    path = adapt_dir / path
                if path.is_file():
                    candidates.append(path.resolve())
    candidates.append(final_checkpoint.resolve())
    deduplicated: list[Path] = []
    seen: set[Path] = set()
    for checkpoint in candidates:
        if checkpoint not in seen:
            seen.add(checkpoint)
            deduplicated.append(checkpoint)
    return deduplicated


def _salvage_airv_submission(
    eval_dir: Path,
    challenges: Mapping[str, Any],
    expected_task_ids: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Keep finished AIRV queries when the evaluator is killed mid-run."""
    try:
        nested = _find_nested_submission(eval_dir)
    except FileNotFoundError:
        return None
    try:
        raw = _read_json(nested)
    except Exception:
        return None
    if not isinstance(raw, Mapping) or not raw:
        return None
    repaired, report = repair_submission(
        raw,
        challenges,
        expected_task_ids=expected_task_ids,
    )
    real_queries = 0
    for task_id in expected_task_ids:
        for query_index, query in enumerate(challenges[task_id]["test"]):
            row = repaired[task_id][query_index]
            if row["attempt_1"] != query["input"] or row["attempt_2"] != query["input"]:
                real_queries += 1
    if real_queries <= 0:
        return None
    report = dict(report)
    report["salvaged_query_count"] = real_queries
    report["nested_submission"] = str(nested)
    return repaired, report


def _find_nested_submission(eval_dir: Path) -> Path:
    candidates = sorted(
        (
            path
            for path in eval_dir.rglob("submission.json")
            if "evaluators" in path.parts
        ),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"No DRM evaluator submission below {eval_dir}")
    return candidates[-1]


def _base_worker_env(
    *, root: Path, cohort: Cohort, gpu_index: int, compile_enabled: bool
) -> dict[str, str]:
    env = dict(os.environ)
    parent_visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if parent_visible and parent_visible != "-1":
        visible_tokens = [
            token.strip() for token in parent_visible.split(",") if token.strip()
        ]
        if visible_tokens:
            gpu_token = visible_tokens[gpu_index % len(visible_tokens)]
        else:
            gpu_token = str(gpu_index)
    else:
        gpu_token = str(gpu_index)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu_token,
            "PYTHONPATH": str(root),
            "WANDB_MODE": "disabled",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "NUMBA_CACHE_DIR": str(cohort.root / "cache" / "numba"),
            "TORCHINDUCTOR_CACHE_DIR": str(cohort.root.parent.parent / "cache" / f"gpu_{gpu_index}"),
        }
    )
    if compile_enabled:
        env.pop("DISABLE_COMPILE", None)
        env.setdefault("TORCH_COMPILE_MODE", "default")
    else:
        env["DISABLE_COMPILE"] = "1"
    return env


def _support_aux_overrides(
    args: argparse.Namespace, *, vicreg_warmup_steps: int
) -> list[str]:
    if args.support_aux == "none":
        return ["support_aux_loss=none", "support_aux_weight=0"]
    return [
        "support_aux_loss=vicreg",
        f"support_aux_weight={args.vicreg_weight}",
        f"support_aux_warmup_steps={vicreg_warmup_steps}",
        f"support_aux_variance_weight={args.vicreg_variance_weight}",
        f"support_aux_covariance_weight={args.vicreg_covariance_weight}",
        f"support_aux_max_examples={args.vicreg_max_examples}",
    ]


def _training_prior_overrides(
    args: argparse.Namespace, *, total_steps: int
) -> tuple[list[str], dict[str, int]]:
    """Scale optional short-TTT priors to the realized cohort horizon."""
    fields = (
        (
            "adversarial_warmup_fraction",
            "arch.adversarial_assistant_warmup_steps",
            "adversarial_assistant_warmup_steps",
        ),
        (
            "weight_noise_warmup_fraction",
            "arch.training_recurrent_weight_noise_warmup_steps",
            "training_recurrent_weight_noise_warmup_steps",
        ),
        (
            "weight_noise_anneal_start_fraction",
            "arch.training_recurrent_weight_noise_anneal_start_step",
            "training_recurrent_weight_noise_anneal_start_step",
        ),
        (
            "weight_noise_anneal_end_fraction",
            "arch.training_recurrent_weight_noise_anneal_end_step",
            "training_recurrent_weight_noise_anneal_end_step",
        ),
    )
    overrides: list[str] = []
    schedule: dict[str, int] = {}
    for argument_name, hydra_name, report_name in fields:
        fraction = getattr(args, argument_name)
        if fraction is None:
            continue
        steps = _resolve_warmup_steps(
            total_steps=total_steps,
            absolute_steps=None,
            fraction=fraction,
        )
        overrides.append(f"{hydra_name}={steps}")
        schedule[report_name] = steps
    start = schedule.get("training_recurrent_weight_noise_anneal_start_step")
    end = schedule.get("training_recurrent_weight_noise_anneal_end_step")
    if start is not None and end is not None and start > end:
        raise ValueError("weight-noise anneal start must not exceed anneal end")
    return overrides, schedule


def _run_stage_with_oom_backoff(  # noqa: PLR0913
    *,
    stage: str,
    initial_batch_size: int,
    retries: int,
    build_command: Any,
    reset_dir: Path,
    cohort: Cohort,
    cwd: Path,
    env: Mapping[str, str],
    deadline: float | None,
    deadline_buffer_seconds: int,
    progress_factory: Any | None = None,
    progress_interval_seconds: int = 120,
) -> int:
    batch_size = initial_batch_size
    for attempt in range(retries + 1):
        if attempt:
            _owned_reset(reset_dir, cohort.root)
        _atomic_write_json(
            reset_dir / STAGE_ATTEMPT_STATE_FILENAME,
            {
                "format_version": 1,
                "stage": stage,
                "attempt": attempt,
                "batch_size": batch_size,
            },
        )
        log_path = cohort.root / "logs" / f"{stage}_attempt_{attempt}_b{batch_size}.log"
        try:
            run_logged_command(
                build_command(batch_size),
                cwd=cwd,
                env=env,
                log_path=log_path,
                deadline=deadline,
                deadline_buffer_seconds=deadline_buffer_seconds,
                label=f"{cohort.label}/gpu{env['CUDA_VISIBLE_DEVICES']}/{stage}/b{batch_size}",
                progress=(
                    progress_factory(batch_size)
                    if progress_factory is not None
                    else None
                ),
                progress_interval_seconds=progress_interval_seconds,
            )
            return batch_size
        except CommandFailure:
            if attempt >= retries or batch_size <= 1 or not _log_contains_oom(log_path):
                raise
            next_batch = max(1, batch_size // 2)
            print(
                f"[{cohort.label}] {stage} OOM at batch {batch_size}; retrying at {next_batch}",
                flush=True,
            )
            batch_size = next_batch
    raise AssertionError("unreachable OOM retry loop")


def _load_cached_cohort_submission(
    cohort: Cohort,
    *,
    run_spec: Mapping[str, Any],
    challenges: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Load a fingerprint-matched cohort result, ignoring corrupt cache rows."""
    run_fingerprint = _json_sha256(run_spec)
    cached_submission = (
        cohort.root / "runs" / run_fingerprint / "submission.json"
    )
    if not cached_submission.is_file():
        return None
    try:
        submission = _read_json(cached_submission)
        validate_submission(
            submission, challenges, expected_task_ids=cohort.eval_task_ids
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(
            f"[{cohort.label}] ignoring invalid cached submission "
            f"{cached_submission}: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return None
    return submission


def run_cohort(
    cohort: Cohort,
    *,
    run_spec: Mapping[str, Any],
    effective_max_steps: int,
    gpu_index: int,
    root: Path,
    checkpoint: Path,
    challenges: Mapping[str, Any],
    args: argparse.Namespace,
    deadline: float | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.monotonic()
    run_fingerprint = _json_sha256(run_spec)
    run_root = cohort.root / "runs" / run_fingerprint
    run_root.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(run_root / "run_spec.json", run_spec)
    adapt_dir = run_root / "adapt"
    eval_dir = run_root / "eval"
    cached_submission = run_root / "submission.json"
    if args.resume:
        submission = _load_cached_cohort_submission(
            cohort,
            run_spec=run_spec,
            challenges=challenges,
        )
    else:
        submission = None
    if submission is not None:
        return submission, {
            "status": "reused_submission",
            "gpu": gpu_index,
            "run_fingerprint": run_fingerprint,
            "seconds": time.monotonic() - started,
        }

    env = _base_worker_env(
        root=root,
        cohort=cohort,
        gpu_index=gpu_index,
        compile_enabled=args.compile,
    )
    deterministic_ttt = bool(getattr(args, "deterministic_ttt", False))
    deterministic_sdpa_backend = str(
        getattr(args, "deterministic_sdpa_backend", "flash")
    )
    if deterministic_ttt:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # Preserve virtual-environment launcher paths. Resolving a venv's `python`
    # symlink to /usr/bin/python discards the venv site-packages for workers.
    python = Path(args.python).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(python)

    data_paths = _cohort_data_paths(cohort, args=args)
    ttt_data_dir = data_paths.ttt
    airv_data_dir = data_paths.airv

    adapted_checkpoint = _latest_adapted_checkpoint(adapt_dir) if args.resume else None
    effective_ttt_batch = args.ttt_batch_size
    if adapted_checkpoint is None and args.resume:
        effective_ttt_batch = _resume_ttt_batch_size(adapt_dir, effective_ttt_batch)
    adapt_epochs = None
    if args.ttt_sampling_mode == "materialized_epochs":
        adapt_epochs = (
            _resolve_adapt_epochs(
                args.adapt_epochs,
                data_path=ttt_data_dir,
                batch_size=effective_ttt_batch,
                max_steps=effective_max_steps,
            )
            if args.adapt_epochs is not None
            else args.ttt_task_epochs_per_parent
        )
    adaptation_budget_arguments = _adaptation_budget_arguments(
        args,
        effective_max_steps=effective_max_steps,
        adapt_epochs=adapt_epochs,
    )
    base_overrides = [
        f"seed={args.seed}",
        "eval_interval=null",
        "checkpoint_every_eval=false",
        "save_optimizer_state=false",
        "eval_trajectory_mode=off",
    ]

    def adaptation_schedule(batch_size: int) -> dict[str, int]:
        total_steps = (
            effective_max_steps
            if args.ttt_sampling_mode == "online_complete_puzzles"
            else _estimated_optimizer_steps(
                data_path=ttt_data_dir,
                adapt_epochs=adapt_epochs,  # type: ignore[arg-type]
                batch_size=batch_size,
                max_steps=effective_max_steps,
            )
        )
        _prior_overrides, prior_schedule = _training_prior_overrides(
            args,
            total_steps=total_steps,
        )
        return {
            "estimated_optimizer_steps": total_steps,
            "lr_warmup_steps": _resolve_warmup_steps(
                total_steps=total_steps,
                absolute_steps=args.lr_warmup_steps,
                fraction=args.lr_warmup_fraction,
            ),
            "vicreg_warmup_steps": _resolve_warmup_steps(
                total_steps=total_steps,
                absolute_steps=args.vicreg_warmup_steps,
                fraction=args.vicreg_warmup_fraction,
            ),
            **prior_schedule,
        }

    if adapted_checkpoint is None:
        adapt_dir.mkdir(parents=True, exist_ok=True)

        def adapt_command(batch_size: int) -> list[str]:
            schedule = adaptation_schedule(batch_size)
            prior_overrides, _prior_schedule = _training_prior_overrides(
                args,
                total_steps=schedule["estimated_optimizer_steps"],
            )
            auxiliary_overrides = _support_aux_overrides(
                args,
                vicreg_warmup_steps=schedule["vicreg_warmup_steps"],
            )
            command = [
                str(python),
                "-u",
                "finetune_checkpoint.py",
                "--config-name",
                args.config_name,
                "--checkpoint",
                str(checkpoint),
                "--data-path",
                str(ttt_data_dir),
                "--output-dir",
                str(adapt_dir),
                *adaptation_budget_arguments,
                "--log-every",
                str(args.log_every),
                "--checkpoint-every",
                str(max(1, args.recovery_every)),
                "--recovery-keep",
                "1",
                "--wandb-mode",
                "disabled",
                "--ema-rate",
                str(args.ema_rate),
                "--gradient-accumulation-steps",
                str(args.ttt_gradient_accumulation_steps),
            ]
            if deterministic_ttt:
                command.extend(
                    [
                        "--deterministic",
                        "--deterministic-sdpa-backend",
                        deterministic_sdpa_backend,
                    ]
                )
            if args.ema_snapshot_every > 0:
                command.extend(
                    ["--ema-snapshot-every", str(args.ema_snapshot_every)]
                )
            command.extend(_adapt_resume_arguments(args.resume, adapt_dir))
            command.extend(
                [
                    f"global_batch_size={batch_size}",
                    f"lr_warmup_steps={schedule['lr_warmup_steps']}",
                    *base_overrides,
                    *auxiliary_overrides,
                    *prior_overrides,
                    *args.hydra_override,
                ]
            )
            # This option uses nargs="*". Keep it last so argparse does not
            # consume the trailing Hydra overrides as snapshot step values.
            if args.ema_snapshot_steps:
                command.extend(
                    ["--ema-snapshot-steps", *map(str, args.ema_snapshot_steps)]
                )
            return command

        effective_ttt_batch = _run_stage_with_oom_backoff(
            stage="ttt",
            initial_batch_size=effective_ttt_batch,
            retries=args.oom_retries,
            build_command=adapt_command,
            reset_dir=adapt_dir,
            cohort=cohort,
            cwd=root,
            env=env,
            deadline=deadline,
            deadline_buffer_seconds=args.deadline_buffer_seconds,
            progress_factory=lambda batch_size: CommandProgress(
                kind="ttt",
                total_units=adaptation_schedule(batch_size)[
                    "estimated_optimizer_steps"
                ],
                unit_name="optimizer_steps",
            ),
            progress_interval_seconds=args.progress_interval_seconds,
        )
        adapted_checkpoint = _latest_adapted_checkpoint(adapt_dir)
        if adapted_checkpoint is None:
            raise FileNotFoundError(f"TTT completed without an adapted checkpoint in {adapt_dir}")

    adapted_checkpoints = _adapted_checkpoint_sequence(
        adapt_dir,
        adapted_checkpoint,
    )
    if args.ema_snapshot_every <= 0:
        adapted_checkpoints = [adapted_checkpoint]
    if not cohort.eval_task_ids:
        return {}, {
            "status": "skipped_airv",
            "gpu": gpu_index,
            "run_fingerprint": run_fingerprint,
            "seconds": time.monotonic() - started,
            "task_count": len(cohort.task_ids),
            "ttt_batch_size": effective_ttt_batch,
            "ttt_gradient_accumulation_steps": args.ttt_gradient_accumulation_steps,
            "ttt_optimizer_batch_size": (
                effective_ttt_batch * args.ttt_gradient_accumulation_steps
            ),
            "eval_batch_size": None,
            "adapted_checkpoint": str(adapted_checkpoint),
            "airv_checkpoint_count": 0,
        }
    eval_dir.mkdir(parents=True, exist_ok=True)
    final_schedule = adaptation_schedule(effective_ttt_batch)
    evaluation_auxiliary_overrides = _support_aux_overrides(
        args,
        vicreg_warmup_steps=final_schedule["vicreg_warmup_steps"],
    )

    def eval_command(batch_size: int) -> list[str]:
        command = [
            str(python),
            "-u",
            (
                "evaluate_checkpoint_ensemble.py"
                if len(adapted_checkpoints) > 1
                else "evaluate_checkpoint.py"
            ),
            "--config-name",
            args.config_name,
        ]
        if len(adapted_checkpoints) > 1:
            command.extend(
                ["--checkpoint-list", *map(str, adapted_checkpoints)]
            )
        else:
            command.extend(["--checkpoint", str(adapted_checkpoints[0])])
        command.extend(
            [
                "--output-dir",
                str(eval_dir),
                f"global_batch_size={batch_size}",
                f"data_paths=[{airv_data_dir}]",
                f"data_paths_test=[{airv_data_dir}]",
                f"eval_seed={args.eval_seed}",
                "eval_trajectory_mode=off",
                *evaluation_auxiliary_overrides,
                *args.hydra_override,
            ]
        )
        return command

    try:
        effective_eval_batch = _run_stage_with_oom_backoff(
            stage="airv",
            initial_batch_size=args.eval_batch_size,
            retries=args.oom_retries,
            build_command=eval_command,
            reset_dir=eval_dir,
            cohort=cohort,
            cwd=root,
            env=env,
            deadline=deadline,
            deadline_buffer_seconds=args.deadline_buffer_seconds,
            progress_factory=lambda batch_size: CommandProgress(
                kind="airv",
                total_units=_estimated_eval_batches(
                    data_path=airv_data_dir,
                    batch_size=batch_size,
                    checkpoint_count=len(adapted_checkpoints),
                ),
                unit_name="batches",
                total_views=(
                    _eval_example_count(airv_data_dir) * len(adapted_checkpoints)
                ),
            ),
            progress_interval_seconds=args.progress_interval_seconds,
        )
    except DeadlineReached:
        salvaged = _salvage_airv_submission(eval_dir, challenges, cohort.eval_task_ids)
        if salvaged is None:
            raise
        submission, submission_repair = salvaged
        print(
            f"[{cohort.label}] salvaged "
            f"{submission_repair.get('salvaged_query_count', 0)} AIRV "
            "queries after deadline",
            flush=True,
        )
        _atomic_write_json(run_root / "submission_repair.json", submission_repair)
        _atomic_write_json(cached_submission, submission)
        return submission, {
            "status": "deadline_partial",
            "gpu": gpu_index,
            "run_fingerprint": run_fingerprint,
            "seconds": time.monotonic() - started,
            "task_count": len(cohort.task_ids),
            "ttt_batch_size": effective_ttt_batch,
            "eval_batch_size": None,
            "adapted_checkpoint": str(adapted_checkpoint),
            "airv_checkpoint_count": len(adapted_checkpoints),
            "nested_submission": submission_repair.get("nested_submission"),
            "submission_repair": submission_repair,
        }
    nested_submission = _find_nested_submission(eval_dir)
    submission, submission_repair = repair_submission(
        _read_json(nested_submission),
        challenges,
        expected_task_ids=cohort.eval_task_ids,
    )
    _atomic_write_json(run_root / "submission_repair.json", submission_repair)
    if submission_repair["status"] == "repaired":
        print(
            f"[{cohort.label}] repaired "
            f"{submission_repair['repaired_attempt_count']} malformed attempt(s) "
            f"across {submission_repair['repaired_query_count']} query row(s); "
            f"cohort predictions preserved",
            flush=True,
        )
    _atomic_write_json(cached_submission, submission)
    return submission, {
        "status": "complete",
        "gpu": gpu_index,
        "run_fingerprint": run_fingerprint,
        "seconds": time.monotonic() - started,
        "task_count": len(cohort.task_ids),
        "ttt_batch_size": effective_ttt_batch,
        "ttt_gradient_accumulation_steps": args.ttt_gradient_accumulation_steps,
        "ttt_optimizer_batch_size": (
            effective_ttt_batch * args.ttt_gradient_accumulation_steps
        ),
        "eval_batch_size": effective_eval_batch,
        "ttt_sampling_mode": args.ttt_sampling_mode,
        "adapt_epochs": adapt_epochs,
        "task_epochs_per_parent_requested": adapt_epochs,
        "optimizer_steps_requested": (
            effective_max_steps
            if args.ttt_sampling_mode == "online_complete_puzzles"
            else None
        ),
        "effective_max_steps": effective_max_steps,
        **final_schedule,
        "adapted_checkpoint": str(adapted_checkpoint),
        "airv_checkpoint_count": len(adapted_checkpoints),
        "airv_checkpoints": [str(path) for path in adapted_checkpoints],
        "nested_submission": str(nested_submission),
        "submission_repair": submission_repair,
    }


def _parse_hydra_override(value: str) -> str:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Hydra overrides must contain '='")
    return value


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _unit_float(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be between zero and one")
    return parsed


def _optional_nonnegative_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    parsed = int(raw)
    if parsed < 0:
        raise ValueError(f"{name} must be non-negative")
    return parsed


def _optional_unit_env(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    parsed = float(raw)
    if not 0 <= parsed <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return parsed


def _ema_rate(value: str) -> float:
    parsed = float(value)
    if not 0 < parsed < 1:
        raise argparse.ArgumentTypeError("EMA rate must be strictly between zero and one")
    return parsed


def _gpu_count_arg(value: str) -> int:
    if str(value).strip().lower() == "auto":
        return detect_gpu_count() or 1
    return _positive_int(value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, default=None)
    parser.add_argument(
        "--solutions",
        type=Path,
        default=(
            Path(os.environ["DRM_SOLUTIONS_PATH"])
            if os.getenv("DRM_SOLUTIONS_PATH", "").strip()
            else None
        ),
        help=(
            "Optional visible/local ground-truth JSON. When omitted, infer the "
            "matching *_solutions.json beside the challenge file. Always ignored "
            "during KAGGLE_IS_COMPETITION_RERUN=true."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.getenv("DRM_CHECKPOINT_PATH", "")) if os.getenv("DRM_CHECKPOINT_PATH") else None,
        required=not bool(os.getenv("DRM_CHECKPOINT_PATH")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(_env("DRM_OUTPUT_DIR", "/kaggle/working/drm")),
    )
    parser.add_argument(
        "--submission-path",
        type=Path,
        default=Path(_env("DRM_SUBMISSION_PATH", "/kaggle/working/submission.json")),
    )
    parser.add_argument(
        "--score-report-path",
        type=Path,
        default=(
            Path(os.environ["DRM_SCORE_REPORT_PATH"])
            if os.getenv("DRM_SCORE_REPORT_PATH", "").strip()
            else None
        ),
        help="Visible/local exact-match score report path (default: beside submission.json).",
    )
    parser.add_argument("--python", default=_env("DRM_PYTHON", sys.executable))
    parser.add_argument(
        "--config-name",
        default=_env(
            "DRM_CONFIG_NAME", "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
        ),
    )
    parser.add_argument("--group-size", default=_env("DRM_TASK_GROUP_SIZE", "auto"))
    parser.add_argument(
        "--max-group-size",
        type=_nonnegative_int,
        default=int(_env("DRM_MAX_GROUP_SIZE", "0")),
        help="Cap parent-task cohort size. 0 leaves auto/all uncapped.",
    )
    parser.add_argument(
        "--auto-cohorts-per-gpu",
        type=_positive_int,
        default=int(
            _env(
                "DRM_AUTO_COHORTS_PER_GPU",
                str(DEFAULT_AUTO_COHORTS_PER_GPU),
            )
        ),
        help="Target number of independently recoverable cohort waves per GPU in auto mode.",
    )
    parser.add_argument(
        "--num-gpus", type=_gpu_count_arg, default=_env("DRM_NUM_GPUS", "auto")
    )
    parser.add_argument(
        "--balance-cohorts",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("DRM_BALANCE_COHORT_COSTS", True),
        help=(
            "Balance whole parent tasks across cohorts using support-pair and "
            "test-item counts; disable to preserve challenge-file order."
        ),
    )
    parser.add_argument(
        "--ttt-num-aug",
        type=_nonnegative_int,
        default=int(_env("DRM_TTT_AUGMENTATION_POOL_PER_PARENT", "300")),
        help="Offline transformed-view reservoir generated for every parent task during TTT.",
    )
    parser.add_argument(
        "--ttt-sampling-mode",
        choices=("materialized_epochs", "online_complete_puzzles"),
        default=_env("DRM_TTT_SAMPLING_MODE", "materialized_epochs").lower(),
        help=(
            "Replay materialized task epochs, or use an exact dynamic-online "
            "optimizer-step stream that keeps complete support puzzles together."
        ),
    )
    parser.add_argument(
        "--airv-num-aug",
        type=_nonnegative_int,
        default=int(_env("DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM", "64")),
        help="Reversible transformed predictions generated for every individual test item.",
    )
    parser.add_argument(
        "--airv-task-ids",
        default=_env("DRM_AIRV_TASK_IDS", ""),
        help=(
            "Optional comma-separated parent task IDs to AIRV. TTT still uses "
            "the full cohort; omitted IDs keep the copy-input fallback."
        ),
    )
    parser.add_argument("--seed", type=int, default=int(_env("DRM_SEED", "42")))
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=int(_env("DRM_EVAL_SEED", "20260803")),
        help="Deterministic DRM remasking/AIRV inference seed.",
    )
    parser.add_argument(
        "--ttt-task-epochs-per-parent",
        type=_positive_int,
        default=int(_env("DRM_TTT_TASK_EPOCHS_PER_PARENT", "3500")),
        help=(
            "Task-view draws per parent ARC task. Every task is visited once per "
            "epoch regardless of cohort size, active-suite size, or OOM batch backoff."
        ),
    )
    parser.add_argument(
        "--ttt-max-steps", type=_nonnegative_int, default=int(_env("DRM_TTT_MAX_STEPS", "3500"))
    )
    parser.add_argument(
        "--ttt-budget-mode",
        choices=("per-task", "per-cohort"),
        default=_env("DRM_TTT_BUDGET_MODE", "per-cohort").lower(),
        help=(
            "Legacy scaling for the optional nonzero --ttt-max-steps safety cap. "
            "The default zero cap leaves task epochs authoritative."
        ),
    )
    legacy_adapt_epochs = os.getenv("DRM_TTT_ADAPT_EPOCHS", "").strip() or None
    parser.add_argument(
        "--adapt-epochs",
        default=legacy_adapt_epochs,
        help="Legacy explicit/auto epoch override; omit to use task epochs per parent.",
    )
    parser.add_argument(
        "--ema-snapshot-every",
        type=_nonnegative_int,
        default=int(_env("DRM_TTT_SNAPSHOT_EVERY", "0")),
        help=(
            "Save an EMA checkpoint every N optimizer steps and pool AIRV votes "
            "across all snapshots; 0 evaluates only the final EMA checkpoint."
        ),
    )
    parser.add_argument(
        "--ema-snapshot-steps",
        type=_positive_int,
        nargs="*",
        default=[
            int(value)
            for value in _env("DRM_TTT_SNAPSHOT_STEPS", "").split(",")
            if value.strip()
        ],
        help=(
            "Preserve EMA inference checkpoints at these exact optimizer steps. "
            "Unlike --ema-snapshot-every, these checkpoints are not pooled into "
            "the runner AIRV result; callers may evaluate them separately."
        ),
    )
    parser.add_argument(
        "--ema-rate",
        type=_ema_rate,
        default=_ema_rate(_env("DRM_TTT_EMA_RATE", "0.999")),
        help="EMA decay used for the final adapted inference checkpoint.",
    )
    parser.add_argument(
        "--ttt-batch-size", type=_positive_int, default=int(_env("DRM_TTT_BATCH_SIZE", "12"))
    )
    parser.add_argument(
        "--ttt-gradient-accumulation-steps",
        type=_positive_int,
        default=int(_env("DRM_TTT_GRADIENT_ACCUMULATION_STEPS", "1")),
        help=(
            "Number of physical TTT microbatches accumulated per optimizer update. "
            "The trainer constructs one logical optimizer batch first, then slices "
            "it into --ttt-batch-size microbatches."
        ),
    )
    parser.add_argument(
        "--eval-batch-size", type=_positive_int, default=int(_env("DRM_EVAL_BATCH_SIZE", "32"))
    )
    parser.add_argument(
        "--support-aux",
        choices=("none", "vicreg"),
        default=_env("DRM_SUPPORT_AUX", "none").lower(),
    )
    parser.add_argument("--vicreg-weight", type=float, default=float(_env("DRM_VICREG_WEIGHT", "0.02")))
    parser.add_argument(
        "--lr-warmup-steps",
        type=_nonnegative_int,
        default=_optional_nonnegative_env("DRM_LR_WARMUP_STEPS"),
        help="Absolute LR warmup override; otherwise use --lr-warmup-fraction.",
    )
    parser.add_argument(
        "--lr-warmup-fraction",
        type=_unit_float,
        default=_unit_float(_env("DRM_LR_WARMUP_FRACTION", "0.14285714285714285")),
    )
    parser.add_argument(
        "--adversarial-warmup-fraction",
        type=_unit_float,
        default=_optional_unit_env("DRM_ADVERSARIAL_WARMUP_FRACTION"),
        help="Optional cohort-relative override for attack-only AAR warmup.",
    )
    parser.add_argument(
        "--weight-noise-warmup-fraction",
        type=_unit_float,
        default=_optional_unit_env("DRM_WEIGHT_NOISE_WARMUP_FRACTION"),
        help="Optional cohort-relative recurrent-weight-noise warmup.",
    )
    parser.add_argument(
        "--weight-noise-anneal-start-fraction",
        type=_unit_float,
        default=_optional_unit_env("DRM_WEIGHT_NOISE_ANNEAL_START_FRACTION"),
        help="Optional cohort-relative recurrent-weight-noise anneal start.",
    )
    parser.add_argument(
        "--weight-noise-anneal-end-fraction",
        type=_unit_float,
        default=_optional_unit_env("DRM_WEIGHT_NOISE_ANNEAL_END_FRACTION"),
        help="Optional cohort-relative recurrent-weight-noise anneal end.",
    )
    parser.add_argument(
        "--vicreg-warmup-steps",
        type=_nonnegative_int,
        default=_optional_nonnegative_env("DRM_VICREG_WARMUP_STEPS"),
        help="Absolute VICReg warmup override; otherwise use --vicreg-warmup-fraction.",
    )
    parser.add_argument(
        "--vicreg-warmup-fraction",
        type=_unit_float,
        default=_unit_float(_env("DRM_VICREG_WARMUP_FRACTION", "0.10")),
    )
    parser.add_argument(
        "--vicreg-variance-weight", type=float, default=float(_env("DRM_VICREG_VARIANCE_WEIGHT", "1.0"))
    )
    parser.add_argument(
        "--vicreg-covariance-weight", type=float, default=float(_env("DRM_VICREG_COVARIANCE_WEIGHT", "0.01"))
    )
    parser.add_argument(
        "--vicreg-max-examples", type=_positive_int, default=int(_env("DRM_VICREG_MAX_EXAMPLES", "4"))
    )
    parser.add_argument(
        "--deadline-seconds", type=_nonnegative_int, default=int(_env("DRM_DEADLINE_SECONDS", "43200"))
    )
    parser.add_argument(
        "--deadline-buffer-seconds", type=_nonnegative_int, default=int(_env("DRM_DEADLINE_BUFFER_SECONDS", "600"))
    )
    parser.add_argument(
        "--minimum-group-seconds", type=_nonnegative_int, default=int(_env("DRM_MINIMUM_GROUP_SECONDS", "300"))
    )
    parser.add_argument("--oom-retries", type=_nonnegative_int, default=int(_env("DRM_OOM_RETRIES", "2")))
    parser.add_argument("--recovery-every", type=_positive_int, default=int(_env("DRM_RECOVERY_EVERY", "500")))
    parser.add_argument("--log-every", type=_positive_int, default=int(_env("DRM_LOG_EVERY", "25")))
    parser.add_argument(
        "--progress-interval-seconds",
        type=_positive_int,
        default=int(_env("DRM_PROGRESS_INTERVAL_SECONDS", "120")),
        help=(
            "Coordinator interval for parsed TTT/AIRV progress, throughput, "
            "and stage ETA messages."
        ),
    )
    parser.add_argument(
        "--public-max-tasks",
        type=_nonnegative_int,
        default=int(_env("DRM_PUBLIC_MAX_TASKS", "0")),
        help=(
            "Submission-safe visible/interactive smoke limit; 0 runs the complete "
            "visible suite. Ignored when KAGGLE_IS_COMPETITION_RERUN=true."
        ),
    )
    parser.add_argument(
        "--max-tasks",
        type=_nonnegative_int,
        default=int(_env("DRM_MAX_TASKS", "0")),
        help=(
            "Legacy fail-closed task limit; prefer --public-max-tasks. Any nonzero "
            "value is forbidden when KAGGLE_IS_COMPETITION_RERUN=true."
        ),
    )
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=_env_flag("DRM_COMPILE", False))
    parser.add_argument(
        "--deterministic-ttt",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("DRM_TTT_DETERMINISTIC", False),
        help=(
            "Require repeatable CUDA kernels for full-weight TTT and include "
            "the policy in cohort cache fingerprints."
        ),
    )
    parser.add_argument(
        "--deterministic-sdpa-backend",
        choices=("math", "flash"),
        default=_env("DRM_TTT_DETERMINISTIC_SDPA_BACKEND", "flash").lower(),
        help=(
            "SDPA backend for deterministic TTT. Flash preserves the "
            "historical forward path and is repeatable under strict mode on "
            "the validated RTX 3090 runtime."
        ),
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=_env_flag("DRM_RESUME", True))
    parser.add_argument(
        "--cleanup-completed-cohorts",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("DRM_CLEANUP_COMPLETED_COHORTS", False),
        help=(
            "After a cohort submission and run report are atomically committed, "
            "remove its generated data arrays, checkpoints, and cache payloads. "
            "Disabled by default for local runs; enable on bounded-disk Kaggle runs."
        ),
    )
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--fail-on-partial", action="store_true")
    parser.add_argument(
        "--allow-zero-drm-success",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("DRM_ALLOW_ZERO_SUCCESS", False),
        help=(
            "Return success when every cohort fails for a non-deadline reason; "
            "the complete copy-input fallback is still written either way."
        ),
    )
    parser.add_argument(
        "--hydra-override",
        action="append",
        type=_parse_hydra_override,
        default=[],
    )
    parsed = parser.parse_args(argv)
    env_overrides = os.getenv(
        "DRM_HYDRA_OVERRIDES",
        "augment_train=true augment_dihedral=true augment_color=true augment_translate=true",
    ).strip()
    if env_overrides:
        for item in env_overrides.split():
            if "=" in item and item not in parsed.hydra_override:
                parsed.hydra_override.append(item)
    if (
        parsed.weight_noise_anneal_start_fraction is not None
        and parsed.weight_noise_anneal_end_fraction is not None
        and parsed.weight_noise_anneal_start_fraction
        > parsed.weight_noise_anneal_end_fraction
    ):
        parser.error(
            "--weight-noise-anneal-start-fraction must not exceed "
            "--weight-noise-anneal-end-fraction"
        )
    parsed.root = root
    return parsed


def _cohort_data_paths(
    cohort: Cohort, *, args: argparse.Namespace
) -> CohortDataPaths:
    data_root = cohort.root / "data"
    same_ids = tuple(cohort.eval_task_ids) == tuple(cohort.task_ids)
    if args.ttt_num_aug == args.airv_num_aug and same_ids:
        shared = data_root / "shared"
        return CohortDataPaths(ttt=shared, airv=shared)
    return CohortDataPaths(ttt=data_root / "ttt", airv=data_root / "airv")


def _prepare_dataset(
    *,
    cohort: Cohort,
    data_dir: Path,
    challenges_path: Path,
    source_sha256: str,
    num_aug: int,
    seed: int,
    task_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    selected_ids = list(cohort.task_ids if task_ids is None else task_ids)
    manifest_path = data_dir / "submission_dataset_manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        expected = {
            "source_sha256": source_sha256,
            "task_ids": selected_ids,
            "num_aug": num_aug,
            "seed": seed,
        }
        mismatches = {
            key: (manifest.get(key), value)
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"Existing cohort dataset does not match this run: {mismatches}; "
                "pass --rebuild-data or use a new output directory"
            )
        return manifest
    data_dir.mkdir(parents=True, exist_ok=True)
    return build_submission_dataset(
        challenges_path=challenges_path,
        output_dir=data_dir,
        task_ids=selected_ids,
        num_aug=num_aug,
        seed=seed,
    )


def _prepare_cohort_data(
    cohort: Cohort,
    *,
    challenges_path: Path,
    source_sha256: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    data_root = cohort.root / "data"
    if args.rebuild_data and data_root.exists():
        _owned_reset(data_root, cohort.root)
    paths = _cohort_data_paths(cohort, args=args)
    seed = args.seed + cohort.index
    ttt_manifest = _prepare_dataset(
        cohort=cohort,
        data_dir=paths.ttt,
        challenges_path=challenges_path,
        source_sha256=source_sha256,
        num_aug=args.ttt_num_aug,
        seed=seed,
        task_ids=cohort.task_ids,
    )
    airv_manifest = (
        ttt_manifest
        if paths.airv == paths.ttt
        else _prepare_dataset(
            cohort=cohort,
            data_dir=paths.airv,
            challenges_path=challenges_path,
            source_sha256=source_sha256,
            num_aug=args.airv_num_aug,
            seed=seed,
            task_ids=cohort.eval_task_ids,
        )
    )
    return {
        "ttt": ttt_manifest,
        "airv": airv_manifest,
        "ttt_data_path": str(paths.ttt),
        "airv_data_path": str(paths.airv),
        "shared_dataset": paths.ttt == paths.airv,
    }


def _protocol_label(group_size: int, task_count: int) -> str:
    return (
        "paper_grouping_single_process"
        if group_size >= task_count
        else "independent_task_cohorts"
    )


def _cleanup_cohort_after_commit(
    cohort: Cohort,
    details: Mapping[str, Any],
    *,
    enabled: bool,
) -> dict[str, Any]:
    """Best-effort reclaim of a committed cohort's disposable artifacts."""
    status = details.get("status")
    try:
        result = cleanup_completed_cohort_storage(
            cohort.root,
            status=str(status) if status is not None else "",
            enabled=enabled,
        )
    except Exception as exc:  # cleanup must not turn a valid result into a failure
        result = {
            "status": "error",
            "cohort_root": str(cohort.root),
            "cohort_status": status,
            "removed_file_count": 0,
            "removed_bytes": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(
            f"[{cohort.label}] storage cleanup failed without invalidating "
            f"the committed submission: {type(exc).__name__}: {exc}",
            flush=True,
        )
    else:
        if result.get("status") == "cleaned":
            print(
                f"[{cohort.label}] reclaimed "
                f"{result.get('removed_bytes', 0)} bytes of disposable storage",
                flush=True,
            )
        elif result.get("status") == "error":
            print(
                f"[{cohort.label}] storage cleanup encountered "
                f"{len(result.get('errors', []))} error(s); committed result preserved",
                flush=True,
            )
    return result


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    args = parse_args(argv)
    started_wall = time.time()
    started = time.monotonic()
    deadline = started + args.deadline_seconds if args.deadline_seconds else None
    challenges_path = resolve_challenges_path(args.challenges)
    output_dir = args.output_dir.expanduser().resolve()
    submission_path = args.submission_path.expanduser().resolve()
    score_report_path = (
        args.score_report_path.expanduser().resolve()
        if args.score_report_path is not None
        else submission_path.with_name("score_report.json")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    all_challenges = _read_json(challenges_path)
    if not isinstance(all_challenges, dict) or not all_challenges:
        raise ValueError("challenge file must be a non-empty JSON object")
    source_task_count = len(all_challenges)
    challenges = all_challenges
    rerun = is_competition_rerun()
    solutions_path = resolve_solutions_path(
        challenges_path,
        args.solutions,
        competition_rerun=rerun,
    )
    if args.max_tasks and rerun:
        raise ValueError("--max-tasks is forbidden during a hidden competition rerun")
    if not rerun:
        if (
            args.max_tasks
            and args.public_max_tasks
            and args.max_tasks != args.public_max_tasks
        ):
            raise ValueError(
                "--max-tasks and --public-max-tasks specify conflicting visible limits"
            )
        visible_task_limit = args.max_tasks or args.public_max_tasks
        if visible_task_limit:
            challenges = dict(list(challenges.items())[:visible_task_limit])
    elif args.public_max_tasks:
        print(
            "[drm-kaggle] competition rerun: ignoring visible-only "
            f"public task limit {args.public_max_tasks}; using all {len(challenges)} hidden tasks",
            flush=True,
        )

    # Materialize a complete competition-shaped artifact before checkpoint,
    # dependency, or GPU validation. A visible-only compute limit leaves the
    # unselected public rows at baseline quality instead of truncating them.
    merged_submission = fallback_submission(all_challenges)
    validate_submission(merged_submission, all_challenges)
    _atomic_write_json(submission_path, merged_submission)

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    available_gpus = detect_gpu_count()
    if available_gpus <= 0:
        raise RuntimeError("DRM Kaggle runner requires at least one visible NVIDIA GPU")
    gpu_count = min(args.num_gpus, available_gpus, len(challenges))
    group_size = parse_group_size(
        args.group_size,
        task_count=len(challenges),
        gpu_count=gpu_count,
        auto_cohorts_per_gpu=args.auto_cohorts_per_gpu,
        max_group_size=args.max_group_size,
    )
    grouped_ids = (
        partition_balanced_task_ids(
            challenges,
            group_size,
            ttt_task_epochs_per_parent=args.ttt_task_epochs_per_parent,
            airv_augmentations_per_test_item=args.airv_num_aug,
        )
        if args.balance_cohorts
        else partition_task_ids(list(challenges), group_size)
    )
    requested_airv = parse_task_id_list(args.airv_task_ids)
    if requested_airv is not None:
        unknown_airv = [task_id for task_id in requested_airv if task_id not in challenges]
        if unknown_airv:
            raise ValueError(
                f"AIRV task ids not in the challenge file: {unknown_airv[:5]}"
            )
    built_cohorts: list[tuple[tuple[str, ...], tuple[str, ...] | None]] = []
    for task_ids in grouped_ids:
        airv_ids = resolve_cohort_airv_task_ids(
            task_ids,
            requested_airv,
            available=list(challenges),
        )
        if requested_airv is not None and not airv_ids:
            continue
        built_cohorts.append(
            (task_ids, None if requested_airv is None else airv_ids)
        )
    cohorts = [
        Cohort(
            index=index,
            task_ids=task_ids,
            root=output_dir / "cohorts" / f"cohort_{index:04d}",
            airv_task_ids=airv_ids,
        )
        for index, (task_ids, airv_ids) in enumerate(built_cohorts)
    ]
    if not cohorts:
        raise ValueError("no TTT cohorts remain after applying AIRV task-id filter")
    reference_group_size = max(1, math.ceil(len(challenges) / gpu_count))
    cohort_max_steps = {
        cohort.label: resolve_cohort_max_steps(
            args.ttt_max_steps,
            cohort_task_count=len(cohort.task_ids),
            reference_group_size=reference_group_size,
            budget_mode=args.ttt_budget_mode,
        )
        for cohort in cohorts
    }

    planning_estimate = _estimate_run_plan(
        challenges,
        cohorts,
        gpu_count=gpu_count,
        ttt_task_epochs_per_parent=args.ttt_task_epochs_per_parent,
        ttt_batch_size=args.ttt_batch_size,
        airv_augmentations_per_test_item=args.airv_num_aug,
        cohort_max_steps=cohort_max_steps,
        ema_snapshot_every=args.ema_snapshot_every,
        ttt_sampling_mode=args.ttt_sampling_mode,
    )
    support_pair_count = sum(len(task["train"]) for task in challenges.values())
    query_count = sum(len(task["test"]) for task in challenges.values())
    cohort_sizes = [len(cohort.task_ids) for cohort in cohorts]
    min_cohort_size = min(cohort_sizes)
    max_cohort_size = max(cohort_sizes)
    cohort_size_text = (
        f"{min_cohort_size} tasks/cohort"
        if min_cohort_size == max_cohort_size
        else f"{min_cohort_size}-{max_cohort_size} tasks/cohort"
    )
    selected_tasks_text = (
        str(len(challenges))
        if len(challenges) == source_task_count
        else f"{len(challenges)}/{source_task_count}"
    )
    usable_deadline_seconds = (
        max(0, args.deadline_seconds - args.deadline_buffer_seconds)
        if args.deadline_seconds
        else math.inf
    )
    print(
        f"[drm-kaggle] plan: {'rerun' if rerun else 'visible'} "
        f"tasks={selected_tasks_text} support_pairs={support_pair_count} "
        f"test_items={query_count}; GPUs={gpu_count}; cohorts={len(cohorts)} "
        f"({planning_estimate['wave_count']} waves, {cohort_size_text}); "
        f"work~={planning_estimate['total_ttt_steps']} TTT steps + "
        f"<={planning_estimate['total_airv_views_upper_bound']} AIRV views; "
        f"estimated critical path~="
        f"{_format_duration(planning_estimate['critical_path_seconds'])} "
        f"(TTT {_format_duration(planning_estimate['critical_path_ttt_seconds'])} + "
        f"AIRV {_format_duration(planning_estimate['critical_path_airv_seconds'])} "
        f"at {PLANNING_TTT_SECONDS_PER_STEP:g}s/step and "
        f"{PLANNING_AIRV_VIEWS_PER_SECOND:g} views/s/L4; excludes startup/OOM); "
        f"usable deadline={_format_duration(usable_deadline_seconds)}",
        flush=True,
    )
    print(
        "[drm-kaggle] live progress: every "
        f"{_format_duration(args.progress_interval_seconds)}; "
        "TTT uses completed optimizer steps, AIRV uses completed views",
        flush=True,
    )

    source_sha256 = _sha256(challenges_path)
    print(f"[drm-kaggle] fingerprinting checkpoint {checkpoint}", flush=True)
    checkpoint_sha256 = _sha256(checkpoint)
    runtime_sha256 = _runtime_source_sha256(args.root)
    cohort_run_specs = {
        cohort.label: _cohort_run_spec(
            cohort,
            args=args,
            effective_max_steps=cohort_max_steps[cohort.label],
            challenge_sha256=source_sha256,
            checkpoint_sha256=checkpoint_sha256,
            runtime_sha256=runtime_sha256,
        )
        for cohort in cohorts
    }
    run_report: dict[str, Any] = {
        "format_version": 1,
        "status": "preparing",
        "challenge_path": str(challenges_path),
        "challenge_sha256": source_sha256,
        "competition_rerun": is_competition_rerun(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "runtime_sha256": runtime_sha256,
        "config_name": args.config_name,
        "support_aux": args.support_aux,
        "vicreg_is_drm_extension": args.support_aux == "vicreg",
        "ttt_ema_rate": args.ema_rate,
        "ttt_deterministic_cuda": args.deterministic_ttt,
        "ttt_deterministic_sdpa_backend": args.deterministic_sdpa_backend,
        "training_seed": args.seed,
        "eval_seed": args.eval_seed,
        "training_prior_schedule_fractions": {
            "adversarial_warmup": args.adversarial_warmup_fraction,
            "weight_noise_warmup": args.weight_noise_warmup_fraction,
            "weight_noise_anneal_start": args.weight_noise_anneal_start_fraction,
            "weight_noise_anneal_end": args.weight_noise_anneal_end_fraction,
        },
        "source_task_count": source_task_count,
        "submission_task_count": source_task_count,
        "task_count": len(challenges),
        "public_task_limit_requested": args.public_max_tasks,
        "public_task_limit_applied": (
            len(challenges) if not rerun and len(challenges) < source_task_count else 0
        ),
        "support_pair_count": support_pair_count,
        "query_count": query_count,
        "gpu_count": gpu_count,
        "available_gpu_count": available_gpus,
        "requested_group_size": args.group_size,
        "auto_cohorts_per_gpu": args.auto_cohorts_per_gpu,
        "resolved_group_size": group_size,
        "cohort_balance": (
            "lpt_support_and_query_cost" if args.balance_cohorts else "input_order"
        ),
        "ttt_sampling_mode": args.ttt_sampling_mode,
        "ttt_microbatch_size": args.ttt_batch_size,
        "ttt_gradient_accumulation_steps": args.ttt_gradient_accumulation_steps,
        "ttt_optimizer_batch_size": (
            args.ttt_batch_size * args.ttt_gradient_accumulation_steps
        ),
        "ttt_budget_unit": (
            "optimizer_steps_per_cohort"
            if args.ttt_sampling_mode == "online_complete_puzzles"
            else "task_epochs_per_parent"
        ),
        "ttt_task_epochs_per_parent": (
            args.ttt_task_epochs_per_parent
            if args.ttt_sampling_mode == "materialized_epochs"
            else None
        ),
        "ttt_augmentation_pool_per_parent": args.ttt_num_aug,
        "ttt_max_steps_per_cohort_cap": args.ttt_max_steps,
        "ttt_max_steps_cap_mode": args.ttt_budget_mode,
        "ttt_reference_group_size_for_legacy_cap": reference_group_size,
        "airv_augmentations_per_test_item": args.airv_num_aug,
        "airv_views_per_test_item_upper_bound": args.airv_num_aug + 1,
        "cohort_count": len(cohorts),
        "planning_estimate": planning_estimate,
        "protocol": _protocol_label(group_size, len(challenges)),
        "paper_note": (
            "The DRM paper jointly adapted one shared model over the complete target suite. "
            "Independent cohorts reset from the same pretrained checkpoint and merge predictions, not weights."
        ),
        "submission_path": str(submission_path),
        "score_report_path": str(score_report_path),
        "solutions_path": str(solutions_path) if solutions_path is not None else None,
        "cleanup_completed_cohorts": bool(args.cleanup_completed_cohorts),
        "started_unix": started_wall,
        "cohorts": {},
    }
    report_path = output_dir / "run_report.json"
    prehydrated_cohorts: set[str] = set()
    for cohort in cohorts:
        cohort.root.mkdir(parents=True, exist_ok=True)
        run_spec = cohort_run_specs[cohort.label]
        cohort_support_pairs = sum(
            len(challenges[task_id]["train"]) for task_id in cohort.task_ids
        )
        cohort_query_items = sum(
            len(challenges[task_id]["test"]) for task_id in cohort.eval_task_ids
        )
        run_report["cohorts"][cohort.label] = {
            "status": "queued",
            "task_ids": list(cohort.task_ids),
            "airv_task_ids": list(cohort.eval_task_ids),
            "task_count": len(cohort.task_ids),
            "support_pair_count": cohort_support_pairs,
            "query_count": cohort_query_items,
            "requested_ttt_task_view_draws": (
                args.ttt_task_epochs_per_parent * len(cohort.task_ids)
                if args.ttt_sampling_mode == "materialized_epochs"
                else None
            ),
            "requested_ttt_optimizer_steps": (
                cohort_max_steps[cohort.label]
                if args.ttt_sampling_mode == "online_complete_puzzles"
                else None
            ),
            "requested_airv_query_views_upper_bound": (
                (args.airv_num_aug + 1) * cohort_query_items
            ),
            "run_fingerprint": _json_sha256(run_spec),
            "effective_max_steps": cohort_max_steps[cohort.label],
        }
        if args.resume:
            cached_submission = _load_cached_cohort_submission(
                cohort,
                run_spec=run_spec,
                challenges=challenges,
            )
            if cached_submission is not None:
                for task_id in cohort.eval_task_ids:
                    merged_submission[task_id] = cached_submission[task_id]
                prehydrated_cohorts.add(cohort.label)
                run_report["cohorts"][cohort.label].update(
                    {
                        "status": "reused_submission",
                        "gpu": None,
                        "seconds": 0.0,
                    }
                )
    if prehydrated_cohorts:
        remaining_cohorts = [
            cohort for cohort in cohorts if cohort.label not in prehydrated_cohorts
        ]
        remaining_plan = _estimate_run_plan(
            challenges,
            remaining_cohorts,
            gpu_count=gpu_count,
            ttt_task_epochs_per_parent=args.ttt_task_epochs_per_parent,
            ttt_batch_size=args.ttt_batch_size,
            airv_augmentations_per_test_item=args.airv_num_aug,
            cohort_max_steps=cohort_max_steps,
            ema_snapshot_every=args.ema_snapshot_every,
            ttt_sampling_mode=args.ttt_sampling_mode,
        )
        reused_task_count = sum(
            len(cohort.task_ids)
            for cohort in cohorts
            if cohort.label in prehydrated_cohorts
        )
        run_report["remaining_planning_estimate_after_resume"] = remaining_plan
        print(
            f"[drm-kaggle] resume: reused {len(prehydrated_cohorts)}/"
            f"{len(cohorts)} cohorts ({reused_task_count} tasks); "
            f"remaining={len(remaining_cohorts)} cohorts; revised critical path~="
            f"{_format_duration(remaining_plan['critical_path_seconds'])}",
            flush=True,
        )
    validate_submission(merged_submission, all_challenges)
    _atomic_write_json(submission_path, merged_submission)
    _atomic_write_json(report_path, run_report)
    if prehydrated_cohorts:
        for cohort in cohorts:
            if cohort.label not in prehydrated_cohorts:
                continue
            cleanup_result = _cleanup_cohort_after_commit(
                cohort,
                run_report["cohorts"][cohort.label],
                enabled=args.cleanup_completed_cohorts,
            )
            run_report["cohorts"][cohort.label]["storage_cleanup"] = cleanup_result
        _atomic_write_json(report_path, run_report)

    work_queue: queue.Queue[Cohort] = queue.Queue()
    for cohort in cohorts:
        if cohort.label not in prehydrated_cohorts:
            work_queue.put(cohort)
    state_lock = threading.Lock()
    # The legacy converter seeds NumPy's process-global RNG, so builds must be
    # serialized. Doing them lazily still pipelines conversion behind active
    # GPU work instead of front-loading every cohort before TTT can start.
    data_build_lock = threading.Lock()

    def gpu_worker(gpu_index: int) -> None:
        while True:
            try:
                cohort = work_queue.get_nowait()
            except queue.Empty:
                return
            stage = "data"
            try:
                if _remaining_seconds(deadline) <= max(
                    args.minimum_group_seconds, args.deadline_buffer_seconds
                ):
                    raise DeadlineReached("not enough time to start another cohort")
                with state_lock:
                    run_report["cohorts"][cohort.label].update(
                        {"status": "building_data", "gpu": gpu_index}
                    )
                    _atomic_write_json(report_path, run_report)
                with data_build_lock:
                    if _remaining_seconds(deadline) <= max(
                        args.minimum_group_seconds,
                        args.deadline_buffer_seconds,
                    ):
                        raise DeadlineReached(
                            "not enough time to build another cohort dataset"
                        )
                    manifest = _prepare_cohort_data(
                        cohort,
                        challenges_path=challenges_path,
                        source_sha256=source_sha256,
                        args=args,
                    )
                stage = "run"
                with state_lock:
                    run_report["cohorts"][cohort.label].update(
                        {
                            "status": "running",
                            "gpu": gpu_index,
                            "dataset_manifest": manifest,
                        }
                    )
                    _atomic_write_json(report_path, run_report)
                submission, details = run_cohort(
                    cohort,
                    run_spec=cohort_run_specs[cohort.label],
                    effective_max_steps=cohort_max_steps[cohort.label],
                    gpu_index=gpu_index,
                    root=args.root,
                    checkpoint=checkpoint,
                    challenges=challenges,
                    args=args,
                    deadline=deadline,
                )
                with state_lock:
                    for task_id in cohort.eval_task_ids:
                        merged_submission[task_id] = submission[task_id]
                    validate_submission(merged_submission, all_challenges)
                    _atomic_write_json(submission_path, merged_submission)
                    run_report["cohorts"][cohort.label].update(details)
                    run_report["cohorts"][cohort.label]["task_ids"] = list(
                        cohort.task_ids
                    )
                    _atomic_write_json(report_path, run_report)
                    committed_details = dict(run_report["cohorts"][cohort.label])
                cleanup_result = _cleanup_cohort_after_commit(
                    cohort,
                    committed_details,
                    enabled=args.cleanup_completed_cohorts,
                )
                with state_lock:
                    run_report["cohorts"][cohort.label]["storage_cleanup"] = (
                        cleanup_result
                    )
                    _atomic_write_json(report_path, run_report)
                    completed_so_far = [
                        value
                        for value in run_report["cohorts"].values()
                        if value.get("status") in {"complete", "reused_submission"}
                    ]
                    completed_tasks_so_far = sum(
                        int(value["task_count"]) for value in completed_so_far
                    )
                    print(
                        "[drm-kaggle] overall progress: "
                        f"cohorts={len(completed_so_far)}/{len(cohorts)}; "
                        f"DRM tasks={completed_tasks_so_far}/{len(challenges)}; "
                        f"elapsed={_format_duration(time.monotonic() - started)}",
                        flush=True,
                    )
            except Exception as exc:
                with state_lock:
                    status = (
                        "deadline_skipped"
                        if isinstance(exc, DeadlineReached)
                        else "data_build_failed"
                        if stage == "data"
                        else "failed"
                    )
                    run_report["cohorts"][cohort.label].update(
                        {
                            "status": status,
                            "gpu": gpu_index,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    _atomic_write_json(report_path, run_report)
                print(f"[{cohort.label}] {type(exc).__name__}: {exc}", flush=True)
            finally:
                work_queue.task_done()

    threads = [
        threading.Thread(target=gpu_worker, args=(gpu,), name=f"drm-gpu-{gpu}")
        for gpu in range(gpu_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    validate_submission(merged_submission, all_challenges)
    _atomic_write_json(submission_path, merged_submission)
    complete_statuses = {"complete", "reused_submission", "deadline_partial"}
    completed = [
        label
        for label, details in run_report["cohorts"].items()
        if details.get("status") in complete_statuses
    ]
    incomplete = [
        label
        for label, details in run_report["cohorts"].items()
        if details.get("status") not in complete_statuses
    ]
    run_report.update(
        {
            "status": "complete" if not incomplete else "partial",
            "completed_cohorts": completed,
            "incomplete_cohorts": incomplete,
            "completed_task_count": sum(
                len(run_report["cohorts"][label]["task_ids"]) for label in completed
            ),
            "fallback_task_count": source_task_count
            - sum(
                len(run_report["cohorts"][label]["task_ids"])
                for label in completed
            ),
            "public_limit_fallback_task_count": (
                source_task_count - len(challenges) if not rerun else 0
            ),
            "runtime_seconds": time.monotonic() - started,
            "finished_unix": time.time(),
        }
    )
    if rerun:
        score_report: dict[str, Any] = {
            "status": "skipped_competition_rerun",
            "competition_rerun": True,
            "challenge_path": str(challenges_path),
            "solutions_path": None,
            "reason": "Hidden competition reruns must not access ground-truth labels.",
        }
        print("[drm-kaggle] scoring skipped for hidden competition rerun", flush=True)
    elif solutions_path is None:
        score_report = {
            "status": "ground_truth_unavailable",
            "competition_rerun": False,
            "challenge_path": str(challenges_path),
            "solutions_path": None,
            "reason": "No matching visible/local solutions JSON was found.",
        }
        print(
            "[drm-kaggle] ground truth unavailable; submission was not scored",
            flush=True,
        )
    else:
        try:
            solutions = _read_json(solutions_path)
            if not isinstance(solutions, Mapping):
                raise ValueError("solution file must be a JSON object")
            score_report = score_submission(merged_submission, solutions)
            score_report.update(
                {
                    "competition_rerun": False,
                    "challenge_path": str(challenges_path),
                    "solutions_path": str(solutions_path),
                    "submission_path": str(submission_path),
                }
            )
            print(
                "[drm-kaggle] exact-match score: "
                f"attempt1_queries={score_report['attempt_1_query_hits']}/"
                f"{score_report['query_count']} "
                f"({score_report['attempt_1_query_accuracy']:.2%}); "
                f"top2_queries={score_report['top_2_query_hits']}/"
                f"{score_report['query_count']} "
                f"({score_report['top_2_query_accuracy']:.2%}); "
                f"attempt1_tasks={score_report['attempt_1_task_hits']}/"
                f"{score_report['task_count']} "
                f"({score_report['attempt_1_task_accuracy']:.2%}); "
                f"top2_tasks={score_report['top_2_task_hits']}/"
                f"{score_report['task_count']} "
                f"({score_report['top_2_task_accuracy']:.2%})",
                flush=True,
            )
        except Exception as exc:
            score_report = {
                "status": "scoring_failed",
                "competition_rerun": False,
                "challenge_path": str(challenges_path),
                "solutions_path": str(solutions_path),
                "submission_path": str(submission_path),
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"[drm-kaggle] scoring failed without invalidating submission: {exc}",
                flush=True,
            )
    _atomic_write_json(score_report_path, score_report)
    run_report["scoring"] = score_report
    _atomic_write_json(report_path, run_report)
    print(
        f"[drm-kaggle] status={run_report['status']} "
        f"completed={len(completed)}/{len(cohorts)} submission={submission_path}",
        flush=True,
    )
    non_deadline_failures = [
        label
        for label in incomplete
        if run_report["cohorts"][label].get("status")
        in {"failed", "data_build_failed"}
    ]
    if args.fail_on_partial and incomplete:
        return 1
    if not completed and non_deadline_failures and not args.allow_zero_drm_success:
        print(
            "[drm-kaggle] every DRM cohort failed; refusing a silent 100% fallback run",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
