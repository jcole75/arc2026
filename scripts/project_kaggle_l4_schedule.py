#!/usr/bin/env python3
"""Project ARC score only from work that fits an executable L4 schedule.

The projection bootstraps matched, independently scored task rows.  Every
sampled task is dispatched to an explicit worker and contributes score only if
that arm finishes before the notebook cutoff.  Multi-arm strategies include a
barrier and optional model/startup cost between arms, so an oracle source union
that cannot actually be generated before the deadline receives no credit.

This is a retrospective planning model, not a hidden-score claim.  It never
uses labels for routing: sampled order is random, and all score fields are read
only after the schedule has been fixed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any


@dataclass(frozen=True)
class TaskProfile:
    task_id: str
    seconds: float
    official_points: float
    strict_points: float
    official_exact: int
    strict_exact: int


@dataclass(frozen=True)
class Arm:
    label: str
    path: Path
    sha256: str
    profiles: dict[str, TaskProfile]
    task_cap_seconds: float | None
    stage_startup_seconds: float
    time_scale: float


def _labeled_value(value: str, *, kind: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"{kind} must be LABEL=VALUE")
    label, raw = value.split("=", 1)
    if not label or not raw:
        raise argparse.ArgumentTypeError(f"{kind} must have non-empty LABEL and VALUE")
    return label, raw


def _load_arm(
    label: str,
    path: Path,
    *,
    task_cap_seconds: float | None,
    stage_startup_seconds: float,
    time_scale: float,
) -> Arm:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"{label}: score must be a JSON object")
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{label}: score has no task rows")
    expected = int(payload.get("task_count") or len(tasks))
    if len(tasks) != expected:
        raise ValueError(f"{label}: found {len(tasks)} tasks, expected {expected}")

    profiles: dict[str, TaskProfile] = {}
    for row in tasks:
        if not isinstance(row, dict):
            raise ValueError(f"{label}: task row is not an object")
        task_id = str(row.get("task_id") or "")
        if not task_id or task_id in profiles:
            raise ValueError(f"{label}: missing or duplicate task_id {task_id!r}")
        seconds = float(row.get("seconds") or 0.0)
        official = float(row.get("top2_points") or 0.0)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{label}/{task_id}: invalid task seconds {seconds!r}")
        if not 0.0 <= official <= 1.0:
            raise ValueError(f"{label}/{task_id}: invalid official points {official!r}")
        strict_admitted = row.get("strict_admitted") is True
        strict = official if strict_admitted else 0.0
        profiles[task_id] = TaskProfile(
            task_id=task_id,
            seconds=seconds,
            official_points=official,
            strict_points=strict,
            official_exact=int(official == 1.0),
            strict_exact=int(strict == 1.0),
        )
    return Arm(
        label=label,
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        profiles=profiles,
        task_cap_seconds=task_cap_seconds,
        stage_startup_seconds=stage_startup_seconds,
        time_scale=time_scale,
    )


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot take percentile of an empty list")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _distribution(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "p05": _percentile(values, 0.05),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
    }


def _run_trial(
    *,
    arms: list[Arm],
    sampled_task_ids: list[str],
    workers: int,
    cutoff_seconds: float,
    base_startup_seconds: float,
) -> dict[str, Any]:
    worker_ready = [base_startup_seconds] * workers
    official = [0.0] * len(sampled_task_ids)
    strict = [0.0] * len(sampled_task_ids)
    official_exact = [0] * len(sampled_task_ids)
    strict_exact = [0] * len(sampled_task_ids)
    stages: list[dict[str, Any]] = []

    for arm in arms:
        barrier = max(worker_ready) + arm.stage_startup_seconds
        worker_ready = [barrier] * workers
        attempted = 0
        completed = 0
        scored = 0
        for sample_index, task_id in enumerate(sampled_task_ids):
            worker = min(range(workers), key=lambda index: (worker_ready[index], index))
            started = worker_ready[worker]
            if started >= cutoff_seconds:
                break
            profile = arm.profiles[task_id]
            scaled_seconds = profile.seconds * arm.time_scale
            cap = arm.task_cap_seconds
            duration = scaled_seconds if cap is None else min(scaled_seconds, cap)
            finished = started + duration
            worker_ready[worker] = finished
            attempted += 1
            if finished > cutoff_seconds:
                continue
            completed += 1
            # This is deliberately conservative: a task whose observed solver
            # exceeded a shorter counterfactual cap retains no observed score.
            if cap is not None and scaled_seconds > cap:
                continue
            scored += 1
            official[sample_index] = max(
                official[sample_index], profile.official_points
            )
            strict[sample_index] = max(strict[sample_index], profile.strict_points)
            official_exact[sample_index] = max(
                official_exact[sample_index], profile.official_exact
            )
            strict_exact[sample_index] = max(
                strict_exact[sample_index], profile.strict_exact
            )
        stages.append(
            {
                "label": arm.label,
                "barrier_start_seconds": barrier,
                "attempted_tasks": attempted,
                "completed_tasks": completed,
                "score_eligible_tasks": scored,
                "all_tasks_completed": completed == len(sampled_task_ids),
            }
        )

    used_until = min(max(worker_ready), cutoff_seconds)
    return {
        "official_points": sum(official),
        "strict_points": sum(strict),
        "official_exact": sum(official_exact),
        "strict_exact": sum(strict_exact),
        "used_until_seconds": used_until,
        "stages": stages,
    }


def project_strategy(
    *,
    name: str,
    arms: list[Arm],
    workers: int,
    total_seconds: float,
    final_buffer_seconds: float,
    base_startup_seconds: float,
    hidden_task_count: int,
    trials: int,
    seed: int,
) -> dict[str, Any]:
    if not arms:
        raise ValueError(f"{name}: strategy has no arms")
    task_ids = sorted(arms[0].profiles)
    expected_ids = set(task_ids)
    for arm in arms[1:]:
        if set(arm.profiles) != expected_ids:
            raise ValueError(
                f"{name}: arm {arm.label} does not share the exact matched task panel"
            )
    cutoff = total_seconds - final_buffer_seconds
    if cutoff <= base_startup_seconds:
        raise ValueError(f"{name}: no generation time remains after buffers/startup")

    rng = random.Random(seed)
    rows = []
    for _ in range(trials):
        sampled = [rng.choice(task_ids) for _ in range(hidden_task_count)]
        rows.append(
            _run_trial(
                arms=arms,
                sampled_task_ids=sampled,
                workers=workers,
                cutoff_seconds=cutoff,
                base_startup_seconds=base_startup_seconds,
            )
        )

    result: dict[str, Any] = {
        "name": name,
        "arm_labels": [arm.label for arm in arms],
        "empirical_matched_task_count": len(task_ids),
        "trials": trials,
        "official_points": _distribution([row["official_points"] for row in rows]),
        "strict_points": _distribution([row["strict_points"] for row in rows]),
        "official_exact": _distribution([float(row["official_exact"]) for row in rows]),
        "strict_exact": _distribution([float(row["strict_exact"]) for row in rows]),
        "public_score_percent": _distribution(
            [100.0 * row["official_points"] / hidden_task_count for row in rows]
        ),
        "official_points_per_total_hour": _distribution(
            [row["official_points"] * 3600.0 / total_seconds for row in rows]
        ),
        "probability_every_arm_completed_all_tasks": statistics.fmean(
            float(all(stage["all_tasks_completed"] for stage in row["stages"]))
            for row in rows
        ),
        "stages": [],
    }
    for stage_index, arm in enumerate(arms):
        stages = [row["stages"][stage_index] for row in rows]
        result["stages"].append(
            {
                "label": arm.label,
                "attempted_tasks": _distribution(
                    [float(stage["attempted_tasks"]) for stage in stages]
                ),
                "completed_tasks": _distribution(
                    [float(stage["completed_tasks"]) for stage in stages]
                ),
                "score_eligible_tasks": _distribution(
                    [float(stage["score_eligible_tasks"]) for stage in stages]
                ),
                "probability_all_tasks_completed": statistics.fmean(
                    float(stage["all_tasks_completed"]) for stage in stages
                ),
            }
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="LABEL=SCORE_JSON",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        metavar="NAME=ARM[,ARM...]",
        help="default: one single-arm strategy per --arm",
    )
    parser.add_argument("--cap", action="append", default=[], metavar="ARM=SECONDS")
    parser.add_argument(
        "--stage-startup", action="append", default=[], metavar="ARM=SECONDS"
    )
    parser.add_argument(
        "--time-scale",
        action="append",
        default=[],
        metavar="ARM=FACTOR",
        help="multiply archived task seconds by a measured deployment slowdown factor",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--total-seconds", type=float, default=43_200)
    parser.add_argument("--final-buffer-seconds", type=float, default=600)
    parser.add_argument("--base-startup-seconds", type=float, default=0)
    parser.add_argument("--hidden-task-count", type=int, default=120)
    parser.add_argument("--trials", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2_026_083_1)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _unique_mapping(values: list[str], *, kind: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        label, raw = _labeled_value(value, kind=kind)
        if label in result:
            raise ValueError(f"duplicate {kind} label {label!r}")
        result[label] = raw
    return result


def main() -> int:
    args = parse_args()
    if args.workers <= 0 or args.hidden_task_count <= 0 or args.trials <= 0:
        raise SystemExit("workers, hidden-task-count, and trials must be positive")
    if min(args.total_seconds, args.final_buffer_seconds, args.base_startup_seconds) < 0:
        raise SystemExit("time values must be non-negative")

    arm_paths = _unique_mapping(args.arm, kind="arm")
    caps = {label: float(raw) for label, raw in _unique_mapping(args.cap, kind="cap").items()}
    startups = {
        label: float(raw)
        for label, raw in _unique_mapping(
            args.stage_startup, kind="stage-startup"
        ).items()
    }
    time_scales = {
        label: float(raw)
        for label, raw in _unique_mapping(args.time_scale, kind="time-scale").items()
    }
    unknown = (set(caps) | set(startups) | set(time_scales)) - set(arm_paths)
    if unknown:
        raise SystemExit(f"settings reference unknown arms: {sorted(unknown)}")
    if any(value <= 0 for value in caps.values()) or any(
        value < 0 for value in startups.values()
    ) or any(value <= 0 for value in time_scales.values()):
        raise SystemExit(
            "caps/time scales must be positive and stage startups non-negative"
        )

    arms = {
        label: _load_arm(
            label,
            Path(path),
            task_cap_seconds=caps.get(label),
            stage_startup_seconds=startups.get(label, 0.0),
            time_scale=time_scales.get(label, 1.0),
        )
        for label, path in arm_paths.items()
    }
    if args.strategy:
        strategy_specs = _unique_mapping(args.strategy, kind="strategy")
        strategies = {
            name: [label for label in raw.split(",") if label]
            for name, raw in strategy_specs.items()
        }
    else:
        strategies = {label: [label] for label in arms}
    for name, labels in strategies.items():
        if not labels or any(label not in arms for label in labels):
            raise SystemExit(f"{name}: strategy references missing arms: {labels}")

    payload = {
        "schema_version": 1,
        "protocol": "kaggle-l4-explicit-deadline-bootstrap-v1",
        "authoritative_scope": "deployment planning only; not a hidden-score claim",
        "label_safety": (
            "Sample order and dispatch do not use labels. Scores are applied only "
            "after an arm finishes before the fixed cutoff."
        ),
        "caveats": [
            "Hidden competition logs and task identities are unavailable.",
            "Bootstrap samples assume the matched evaluation panel represents hidden task difficulty.",
            "Counterfactual shorter caps keep observed score only when observed task time was within the cap.",
            "Stochastic reruns can differ from the archived task outcomes.",
        ],
        "schedule": {
            "workers": args.workers,
            "total_seconds": args.total_seconds,
            "final_buffer_seconds": args.final_buffer_seconds,
            "generation_cutoff_seconds": args.total_seconds - args.final_buffer_seconds,
            "base_startup_seconds": args.base_startup_seconds,
            "hidden_task_count": args.hidden_task_count,
            "trials": args.trials,
            "seed": args.seed,
        },
        "arms": {
            label: {
                "score_path": str(arm.path),
                "score_sha256": arm.sha256,
                "task_count": len(arm.profiles),
                "task_cap_seconds": arm.task_cap_seconds,
                "stage_startup_seconds": arm.stage_startup_seconds,
                "time_scale": arm.time_scale,
            }
            for label, arm in arms.items()
        },
        "strategies": [
            project_strategy(
                name=name,
                arms=[arms[label] for label in labels],
                workers=args.workers,
                total_seconds=args.total_seconds,
                final_buffer_seconds=args.final_buffer_seconds,
                base_startup_seconds=args.base_startup_seconds,
                hidden_task_count=args.hidden_task_count,
                trials=args.trials,
                seed=args.seed,
            )
            for name, labels in strategies.items()
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
