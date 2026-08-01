#!/usr/bin/env python3
"""Protocol utilities for the compute-matched elastic-depth/ILSD program.

The functions live outside the shell orchestrator so schedule accounting,
batch selection, and promotion can be unit tested without a GPU.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class MetricAggregate:
    arm: str
    step: int
    pass_sum: float
    mean_accuracy: float
    mean_loss: float
    rows: tuple[Mapping[str, Any], ...]


def layer_applications(
    depth: int, *, h_cycles: int = 3, layers: int = 2
) -> int:
    """Return physical recurrent layer applications, including WRITE calls."""
    if depth <= 0 or h_cycles <= 0 or layers <= 0:
        raise ValueError("depth, h_cycles, and layers must be positive")
    return h_cycles * (depth + 1) * layers


def schedule_accounting(
    depths: Sequence[int],
    steps: Iterable[int],
    *,
    h_cycles: int = 3,
    layers: int = 2,
) -> dict[str, Any]:
    if not depths:
        raise ValueError("elastic depth schedule must not be empty")
    if any(depth <= 0 for depth in depths):
        raise ValueError("elastic depths must all be positive")
    if len(set(depths)) != len(depths):
        raise ValueError("elastic depth schedule must not contain duplicates")
    targets = tuple(steps)
    if not targets or any(step <= 0 for step in targets):
        raise ValueError("accounting targets must all be positive")
    calls_by_depth = {
        str(depth): layer_applications(
            depth, h_cycles=h_cycles, layers=layers
        )
        for depth in depths
    }
    average_depth = sum(depths) / len(depths)
    average_calls = sum(calls_by_depth.values()) / len(depths)
    target_rows = []
    for target in targets:
        scheduled_depths = [depths[index % len(depths)] for index in range(target)]
        counts = {str(depth): scheduled_depths.count(depth) for depth in depths}
        exact_calls = sum(
            int(counts[str(depth)]) * int(calls_by_depth[str(depth)])
            for depth in depths
        )
        target_rows.append(
            {
                "optimizer_steps": target,
                "schedule_periods": target // len(depths),
                "remainder_steps": target % len(depths),
                "depth_counts": counts,
                "total_layer_applications_per_example": exact_calls,
                "mean_layer_applications_per_example": exact_calls / target,
            }
        )
    return {
        "depths": list(depths),
        "period": len(depths),
        "h_cycles": h_cycles,
        "stored_layers": layers,
        "calls_by_depth": calls_by_depth,
        "average_think_depth": average_depth,
        "average_layer_applications_per_example": average_calls,
        "targets": target_rows,
    }


def select_common_batch(
    rows: Sequence[Mapping[str, Any]],
    arms: Sequence[str],
    *,
    minimum_headroom_fraction: float = 0.10,
    near_peak_fraction: float = 0.97,
) -> dict[str, Any]:
    if not arms:
        raise ValueError("batch selection needs at least one arm")
    safe: dict[tuple[str, int], float] = {}
    headroom: dict[tuple[str, int], float] = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        key = (str(row["arm"]), int(row["batch"]))
        fraction = float(row["headroom_fraction"])
        if fraction < minimum_headroom_fraction:
            continue
        safe[key] = float(row["examples_per_second"])
        headroom[key] = fraction
    common = sorted(
        batch
        for batch in {batch for _arm, batch in safe}
        if all((arm, batch) in safe for arm in arms)
    )
    if not common:
        raise ValueError(
            "no common batch has the required VRAM headroom for every arm"
        )
    peaks = {
        arm: max(safe[(arm, batch)] for batch in common) for arm in arms
    }
    near = [
        batch
        for batch in common
        if all(
            safe[(arm, batch)] >= near_peak_fraction * peaks[arm]
            for arm in arms
        )
    ]
    selected = (
        max(near)
        if near
        else max(
            common,
            key=lambda batch: (
                min(safe[(arm, batch)] / peaks[arm] for arm in arms),
                batch,
            ),
        )
    )
    speeds = {arm: safe[(arm, selected)] for arm in arms}
    return {
        "schema_version": 1,
        "selected_batch": selected,
        "minimum_headroom_fraction": minimum_headroom_fraction,
        "common_safe_batches": common,
        "within_three_percent_batches": near,
        "selected_examples_per_second": speeds,
        "selected_headroom_fraction": {
            arm: headroom[(arm, selected)] for arm in arms
        },
        "cross_arm_runtime_correction_required": (
            min(speeds.values()) < near_peak_fraction * max(speeds.values())
        ),
    }


def aggregate_metrics(
    arm: str, rows: Sequence[Mapping[str, Any]], *, step: int
) -> MetricAggregate:
    selected = [
        row
        for row in rows
        if str(row.get("arm")) == arm
        and int(row.get("step", -1)) == step
        and row.get("weight_view") in {"live", "ema"}
    ]
    views = sorted(str(row["weight_view"]) for row in selected)
    if views != ["ema", "live"]:
        raise ValueError(
            f"{arm} step {step} requires exactly live+EMA rows; found {views}"
        )
    return MetricAggregate(
        arm=arm,
        step=step,
        pass_sum=sum(
            float(row["pass_at_1"])
            + float(row["pass_at_2"])
            + float(row["pass_at_32"])
            for row in selected
        ),
        mean_accuracy=sum(float(row["accuracy"]) for row in selected) / 2,
        mean_loss=sum(float(row["lm_loss"]) for row in selected) / 2,
        rows=tuple(selected),
    )


def rank_candidates(
    control: MetricAggregate,
    candidates: Sequence[MetricAggregate],
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("candidate ranking needs at least one candidate")
    ranked = sorted(
        candidates,
        key=lambda item: (
            -item.pass_sum,
            -item.mean_accuracy,
            item.mean_loss,
            item.arm,
        ),
    )
    winner = ranked[0]
    promoted = winner.pass_sum > control.pass_sum or (
        winner.pass_sum == control.pass_sum
        and (
            winner.mean_accuracy >= control.mean_accuracy + 0.003
            or winner.mean_loss <= control.mean_loss - 0.03
        )
    )
    return {
        "schema_version": 1,
        "ranking": "live+EMA pass-sum, mean accuracy, mean loss, arm",
        "gate": (
            "winner aggregate live+EMA pass-sum improves control, or ties "
            "with mean accuracy +0.003 or mean loss -0.03"
        ),
        "control": asdict(control),
        "candidates": [asdict(candidate) for candidate in ranked],
        "winner": winner.arm,
        "promoted": promoted,
    }


def stage_compute_seconds(
    arm: str, rows: Sequence[Mapping[str, Any]], *, step: int
) -> tuple[float, int]:
    """Return one stage's compute seconds and invocation-step count.

    Mechanics summaries repeat timing fields on live and EMA metric rows.  The
    duplicates must agree exactly enough to prove that selection did not mix
    reports from different training invocations.
    """
    selected = [
        row
        for row in rows
        if str(row.get("arm")) == arm
        and int(row.get("step", -1)) == step
        and row.get("weight_view") in {"live", "ema"}
    ]
    if sorted(str(row["weight_view"]) for row in selected) != ["ema", "live"]:
        raise ValueError(
            f"{arm} step {step} needs live+EMA timing rows"
        )
    seconds = [float(row["compute_seconds"]) for row in selected]
    invocations = [int(row["invocation_steps"]) for row in selected]
    if not math.isclose(seconds[0], seconds[1], rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f"{arm} step {step} timing duplicates disagree")
    if invocations[0] != invocations[1]:
        raise ValueError(f"{arm} step {step} invocation counts disagree")
    if seconds[0] <= 0 or invocations[0] <= 0:
        raise ValueError(f"{arm} step {step} timing must be positive")
    return seconds[0], invocations[0]


def wallclock_match_plan(
    control: tuple[str, Sequence[Mapping[str, Any]]],
    candidate: tuple[str, Sequence[Mapping[str, Any]]],
    *,
    stage1_step: int = 1000,
    stage2_step: int = 4000,
    threshold_fraction: float = 0.03,
) -> dict[str, Any]:
    """Plan one exact-resume extension for a >3% cumulative runtime gap."""
    if not 0 <= threshold_fraction < 1:
        raise ValueError("wall-clock threshold must be in [0, 1)")
    arms: dict[str, dict[str, Any]] = {}
    for arm, rows in (control, candidate):
        first_seconds, first_steps = stage_compute_seconds(
            arm, rows, step=stage1_step
        )
        second_seconds, second_steps = stage_compute_seconds(
            arm, rows, step=stage2_step
        )
        if first_steps != stage1_step:
            raise ValueError(
                f"{arm}: expected {stage1_step} first-stage invocations, "
                f"found {first_steps}"
            )
        if second_steps != stage2_step - stage1_step:
            raise ValueError(
                f"{arm}: expected {stage2_step-stage1_step} continuation "
                f"invocations, found {second_steps}"
            )
        arms[arm] = {
            "stage_0_to_1000_compute_seconds": first_seconds,
            "stage_1000_to_4000_compute_seconds": second_seconds,
            "cumulative_compute_seconds": first_seconds + second_seconds,
            "recent_seconds_per_step": second_seconds / second_steps,
        }
    ordered_arms = sorted(
        arms,
        key=lambda arm: (arms[arm]["cumulative_compute_seconds"], arm),
    )
    fast_arm, slow_arm = ordered_arms[0], ordered_arms[-1]
    slow_seconds = float(arms[slow_arm]["cumulative_compute_seconds"])
    fast_seconds = float(arms[fast_arm]["cumulative_compute_seconds"])
    slower_fraction = slow_seconds / fast_seconds - 1.0
    extension_required = (
        slower_fraction > threshold_fraction
        and not math.isclose(
            slower_fraction,
            threshold_fraction,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    )
    target_step = stage2_step
    predicted_extension_seconds = 0.0
    if extension_required:
        # Use the explicitly compared cumulative 0->4000 rate.  This makes the
        # target the nearest whole optimizer step whose predicted cumulative
        # runtime equals the slower arm's observed cumulative runtime.
        seconds_per_step = fast_seconds / stage2_step
        ideal_extra_steps = (slow_seconds - fast_seconds) / seconds_per_step
        extra_steps = max(1, int(math.floor(ideal_extra_steps + 0.5)))
        target_step += extra_steps
        predicted_extension_seconds = extra_steps * seconds_per_step
    extension_steps = target_step - stage2_step
    if "variable" in fast_arm:
        extension_depths = [2, 3, 4, 5, 6]
    else:
        extension_depths = [4]
    extension_calls = sum(
        layer_applications(
            extension_depths[(step - 1) % len(extension_depths)]
        )
        for step in range(stage2_step + 1, target_step + 1)
    )
    return {
        "schema_version": 1,
        "comparison": "cumulative compute_seconds: 0->1000 plus 1000->4000",
        "threshold_fraction": threshold_fraction,
        "arms": arms,
        "faster_arm": fast_arm,
        "slower_arm": slow_arm,
        "slower_fraction_relative_to_faster": slower_fraction,
        "extension_required": extension_required,
        "extension_source_step": stage2_step,
        "extension_target_step": target_step,
        "extension_optimizer_steps": extension_steps,
        "extension_depth_schedule": extension_depths,
        "extension_layer_applications_per_example": extension_calls,
        "extension_mean_layer_applications_per_example": (
            extension_calls / extension_steps if extension_steps else 0.0
        ),
        "predicted_extension_seconds": predicted_extension_seconds,
        "predicted_matched_cumulative_seconds": (
            fast_seconds + predicted_extension_seconds
        ),
    }


def write_or_validate(path: Path, payload: Mapping[str, Any]) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise ValueError(f"immutable protocol artifact mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(path)


def _arm_summary(specification: str) -> tuple[str, list[Mapping[str, Any]]]:
    try:
        arm, path_text = specification.split("=", 1)
    except ValueError as error:
        raise ValueError(
            f"summary must use ARM=PATH syntax: {specification}"
        ) from error
    rows = json.loads(Path(path_text).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"mechanics summary must be a JSON list: {path_text}")
    return arm, rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    schedule = subparsers.add_parser("schedule")
    schedule.add_argument("--depths", nargs="+", type=int, required=True)
    schedule.add_argument("--steps", nargs="+", type=int, required=True)
    schedule.add_argument("--h-cycles", type=int, default=3)
    schedule.add_argument("--layers", type=int, default=2)
    schedule.add_argument("--output", type=Path, required=True)

    batch = subparsers.add_parser("select-batch")
    batch.add_argument("--summary", type=Path, required=True)
    batch.add_argument("--arms", nargs="+", required=True)
    batch.add_argument("--output", type=Path, required=True)

    rank = subparsers.add_parser("rank")
    rank.add_argument("--control", required=True, help="ARM=summary.json")
    rank.add_argument(
        "--candidate", action="append", required=True, help="ARM=summary.json"
    )
    rank.add_argument("--step", type=int, required=True)
    rank.add_argument("--output", type=Path, required=True)

    wallclock = subparsers.add_parser("wallclock-plan")
    wallclock.add_argument("--control", required=True, help="ARM=summary.json")
    wallclock.add_argument("--candidate", required=True, help="ARM=summary.json")
    wallclock.add_argument("--output", type=Path, required=True)
    wallclock.add_argument("--threshold", type=float, default=0.03)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "schedule":
        payload = {
            "schema_version": 1,
            **schedule_accounting(
                args.depths,
                args.steps,
                h_cycles=args.h_cycles,
                layers=args.layers,
            ),
        }
    elif args.command == "select-batch":
        with args.summary.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        payload = select_common_batch(rows, args.arms)
    elif args.command == "rank":
        control_arm, control_rows = _arm_summary(args.control)
        candidates = [_arm_summary(spec) for spec in args.candidate]
        payload = rank_candidates(
            aggregate_metrics(control_arm, control_rows, step=args.step),
            [
                aggregate_metrics(arm, rows, step=args.step)
                for arm, rows in candidates
            ],
        )
    elif args.command == "wallclock-plan":
        payload = wallclock_match_plan(
            _arm_summary(args.control),
            _arm_summary(args.candidate),
            threshold_fraction=args.threshold,
        )
    else:  # pragma: no cover - argparse guarantees a known command.
        raise AssertionError(args.command)
    write_or_validate(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
