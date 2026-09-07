#!/usr/bin/env python3
"""Project concurrent multi-source ARC schedules on explicit L4 worker pools.

Every lane receives a fixed number of workers and a label-free task order.
Sources run concurrently, and a prediction contributes only when that lane
finishes the corresponding task before the shared generation cutoff.  This
models deployable split topologies such as two L4 workers per source instead
of treating a historical source union as if it were free.

The report is a retrospective planning aid, not a hidden-score claim.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
from typing import Any

from project_kaggle_l4_schedule import (
    Arm,
    _distribution,
    _load_arm,
    _unique_mapping,
)


@dataclass(frozen=True)
class Lane:
    arm: Arm
    workers: int
    order: str


def _parse_lane(raw: str, arms: dict[str, Arm]) -> Lane:
    parts = raw.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError("lane must be ARM:WORKERS[:forward|reverse]")
    label, workers_raw = parts[:2]
    order = parts[2] if len(parts) == 3 else "forward"
    if label not in arms:
        raise ValueError(f"lane references unknown arm {label!r}")
    workers = int(workers_raw)
    if workers <= 0:
        raise ValueError("lane workers must be positive")
    if order not in {"forward", "reverse"}:
        raise ValueError(f"unsupported lane order {order!r}")
    return Lane(arm=arms[label], workers=workers, order=order)


def _run_parallel_trial(
    *,
    lanes: list[Lane],
    sampled_task_ids: list[str],
    cutoff_seconds: float,
    base_startup_seconds: float,
) -> dict[str, Any]:
    official = [0.0] * len(sampled_task_ids)
    strict = [0.0] * len(sampled_task_ids)
    official_exact = [0] * len(sampled_task_ids)
    strict_exact = [0] * len(sampled_task_ids)
    lane_rows = []
    used_until = base_startup_seconds

    for lane in lanes:
        ready_at = base_startup_seconds + lane.arm.stage_startup_seconds
        worker_ready = [ready_at] * lane.workers
        indices = list(range(len(sampled_task_ids)))
        if lane.order == "reverse":
            indices.reverse()
        attempted = completed = score_eligible = 0
        completed_indices: list[int] = []
        score_eligible_indices: list[int] = []
        for sample_index in indices:
            worker = min(
                range(lane.workers),
                key=lambda index: (worker_ready[index], index),
            )
            started = worker_ready[worker]
            if started >= cutoff_seconds:
                break
            profile = lane.arm.profiles[sampled_task_ids[sample_index]]
            scaled_seconds = profile.seconds * lane.arm.time_scale
            cap = lane.arm.task_cap_seconds
            duration = scaled_seconds if cap is None else min(scaled_seconds, cap)
            finished = started + duration
            worker_ready[worker] = finished
            used_until = max(used_until, min(finished, cutoff_seconds))
            attempted += 1
            if finished > cutoff_seconds:
                continue
            completed += 1
            completed_indices.append(sample_index)
            if cap is not None and scaled_seconds > cap:
                continue
            score_eligible += 1
            score_eligible_indices.append(sample_index)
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
        lane_rows.append(
            {
                "label": lane.arm.label,
                "workers": lane.workers,
                "order": lane.order,
                "attempted_tasks": attempted,
                "completed_tasks": completed,
                "score_eligible_tasks": score_eligible,
                "completed_sample_indices": sorted(completed_indices),
                "score_eligible_sample_indices": sorted(score_eligible_indices),
                "all_tasks_completed": completed == len(sampled_task_ids),
            }
        )

    usable = {
        index
        for lane in lane_rows
        for index in lane["score_eligible_sample_indices"]
    }
    return {
        "official_points": sum(official),
        "strict_points": sum(strict),
        "official_exact": sum(official_exact),
        "strict_exact": sum(strict_exact),
        "tasks_with_any_usable_source": len(usable),
        "used_until_seconds": used_until,
        "lanes": lane_rows,
    }


def project_parallel_strategy(
    *,
    name: str,
    lanes: list[Lane],
    total_workers: int,
    total_seconds: float,
    final_buffer_seconds: float,
    base_startup_seconds: float,
    hidden_task_count: int,
    trials: int,
    seed: int,
) -> dict[str, Any]:
    if not lanes:
        raise ValueError(f"{name}: no lanes")
    allocated = sum(lane.workers for lane in lanes)
    if allocated > total_workers:
        raise ValueError(
            f"{name}: allocated {allocated} workers but only {total_workers} exist"
        )
    task_ids = sorted(lanes[0].arm.profiles)
    expected = set(task_ids)
    for lane in lanes[1:]:
        if set(lane.arm.profiles) != expected:
            raise ValueError(f"{name}: lane panels are not exactly matched")
    cutoff = total_seconds - final_buffer_seconds
    if cutoff <= base_startup_seconds:
        raise ValueError(f"{name}: no generation time after startup/buffer")

    rng = random.Random(seed)
    rows = []
    for _ in range(trials):
        sampled = [rng.choice(task_ids) for _ in range(hidden_task_count)]
        rows.append(
            _run_parallel_trial(
                lanes=lanes,
                sampled_task_ids=sampled,
                cutoff_seconds=cutoff,
                base_startup_seconds=base_startup_seconds,
            )
        )

    result: dict[str, Any] = {
        "name": name,
        "allocated_workers": allocated,
        "unallocated_workers": total_workers - allocated,
        "empirical_matched_task_count": len(task_ids),
        "trials": trials,
        "official_points": _distribution([row["official_points"] for row in rows]),
        "strict_points": _distribution([row["strict_points"] for row in rows]),
        "official_exact": _distribution(
            [float(row["official_exact"]) for row in rows]
        ),
        "strict_exact": _distribution([float(row["strict_exact"]) for row in rows]),
        "public_score_percent": _distribution(
            [100.0 * row["official_points"] / hidden_task_count for row in rows]
        ),
        "tasks_with_any_usable_source": _distribution(
            [float(row["tasks_with_any_usable_source"]) for row in rows]
        ),
        "probability_every_task_has_a_usable_source": statistics.fmean(
            float(row["tasks_with_any_usable_source"] == hidden_task_count)
            for row in rows
        ),
        "lanes": [],
    }
    for lane_index, lane in enumerate(lanes):
        lane_trials = [row["lanes"][lane_index] for row in rows]
        result["lanes"].append(
            {
                "label": lane.arm.label,
                "workers": lane.workers,
                "order": lane.order,
                "attempted_tasks": _distribution(
                    [float(row["attempted_tasks"]) for row in lane_trials]
                ),
                "completed_tasks": _distribution(
                    [float(row["completed_tasks"]) for row in lane_trials]
                ),
                "score_eligible_tasks": _distribution(
                    [float(row["score_eligible_tasks"]) for row in lane_trials]
                ),
                "probability_all_tasks_completed": statistics.fmean(
                    float(row["all_tasks_completed"]) for row in lane_trials
                ),
            }
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, metavar="LABEL=SCORE_JSON")
    parser.add_argument(
        "--parallel-strategy",
        action="append",
        required=True,
        metavar="NAME=ARM:WORKERS:ORDER[,ARM:WORKERS:ORDER...]",
    )
    parser.add_argument("--cap", action="append", default=[], metavar="ARM=SECONDS")
    parser.add_argument(
        "--stage-startup", action="append", default=[], metavar="ARM=SECONDS"
    )
    parser.add_argument(
        "--time-scale", action="append", default=[], metavar="ARM=FACTOR"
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


def main() -> int:
    args = parse_args()
    if args.workers <= 0 or args.hidden_task_count <= 0 or args.trials <= 0:
        raise SystemExit("workers, hidden-task-count, and trials must be positive")
    arm_paths = _unique_mapping(args.arm, kind="arm")
    caps = {
        label: float(value)
        for label, value in _unique_mapping(args.cap, kind="cap").items()
    }
    startups = {
        label: float(value)
        for label, value in _unique_mapping(
            args.stage_startup, kind="stage-startup"
        ).items()
    }
    scales = {
        label: float(value)
        for label, value in _unique_mapping(
            args.time_scale, kind="time-scale"
        ).items()
    }
    unknown = (set(caps) | set(startups) | set(scales)) - set(arm_paths)
    if unknown:
        raise SystemExit(f"settings reference unknown arms: {sorted(unknown)}")
    arms = {
        label: _load_arm(
            label,
            Path(path),
            task_cap_seconds=caps.get(label),
            stage_startup_seconds=startups.get(label, 0.0),
            time_scale=scales.get(label, 1.0),
        )
        for label, path in arm_paths.items()
    }
    strategy_specs = _unique_mapping(args.parallel_strategy, kind="parallel-strategy")
    strategies = {
        name: [_parse_lane(raw_lane, arms) for raw_lane in raw.split(",")]
        for name, raw in strategy_specs.items()
    }
    payload = {
        "schema_version": 1,
        "protocol": "kaggle-l4-explicit-parallel-source-deadline-bootstrap-v1",
        "authoritative_scope": "deployment planning only; not a hidden-score claim",
        "label_safety": (
            "Worker allocation and forward/reverse order are fixed before scores are "
            "applied. A source receives credit only for tasks completed before cutoff."
        ),
        "caveats": [
            "Hidden competition logs and task identities are unavailable.",
            "Bootstrap samples assume the matched panel represents hidden difficulty.",
            "Archived source outcomes are reused and do not model rerun stochasticity.",
            "A real notebook must implement the same worker allocation and task order.",
        ],
        "schedule": {
            "workers": args.workers,
            "total_seconds": args.total_seconds,
            "final_buffer_seconds": args.final_buffer_seconds,
            "generation_cutoff_seconds": args.total_seconds
            - args.final_buffer_seconds,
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
            project_parallel_strategy(
                name=name,
                lanes=lanes,
                total_workers=args.workers,
                total_seconds=args.total_seconds,
                final_buffer_seconds=args.final_buffer_seconds,
                base_startup_seconds=args.base_startup_seconds,
                hidden_task_count=args.hidden_task_count,
                trials=args.trials,
                seed=args.seed,
            )
            for name, lanes in strategies.items()
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
