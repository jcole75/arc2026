#!/usr/bin/env python3
"""Replay APMPO's feedback schedules over completed DRM HolderPO traces.

This is a zero-update diagnostic.  It intentionally uses evaluator-faithful
decoded exact reward, which is binary and therefore satisfies APMPO's [0, 1]
reward assumption.  It does not claim that DRM's existing Holder surrogate is
the paper's PMPO objective.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
from typing import Iterable


DEFAULT_ARMS = ("geometric_p0", "static_p2", "linear_p2_m2")


def apmpo_feedback_parameters(
    decoded_exact_mean: float,
    *,
    gamma: float = 0.8,
    delta: float = 1e-6,
    clip_min: float = 1e-4,
    clip_max: float = 4e-4,
) -> dict[str, float]:
    """Return paper-defined p/FSS schedules for a binary reward batch."""

    if not math.isfinite(decoded_exact_mean) or not 0.0 <= decoded_exact_mean <= 1.0:
        raise ValueError("decoded exact mean must be finite and in [0, 1]")
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and nonnegative")
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError("delta must be finite and positive")
    if (
        not math.isfinite(clip_min)
        or not math.isfinite(clip_max)
        or clip_min < 0.0
        or clip_max < clip_min
    ):
        raise ValueError("clip bounds must be finite and ordered")

    reward_std = math.sqrt(decoded_exact_mean * (1.0 - decoded_exact_mean))
    feedback_stability = decoded_exact_mean / (reward_std + delta)
    exponent = math.exp(-gamma * decoded_exact_mean)
    adaptive_upper_clip = clip_min + (clip_max - clip_min) * math.tanh(
        feedback_stability
    )
    return {
        "decoded_exact_mean": decoded_exact_mean,
        "decoded_exact_std": reward_std,
        "feedback_stability_score": feedback_stability,
        "p": exponent,
        "adaptive_upper_clip": adaptive_upper_clip,
    }


def _distribution(values: Iterable[float]) -> dict[str, float]:
    rows = sorted(float(value) for value in values)
    if not rows or any(not math.isfinite(value) for value in rows):
        raise ValueError("diagnostic distribution must be nonempty and finite")

    def quantile(fraction: float) -> float:
        position = fraction * (len(rows) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return rows[lower]
        weight = position - lower
        return rows[lower] * (1.0 - weight) + rows[upper] * weight

    return {
        "min": rows[0],
        "p25": quantile(0.25),
        "median": median(rows),
        "mean": fmean(rows),
        "p75": quantile(0.75),
        "max": rows[-1],
    }


def read_trace(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"trace row must be an object at {path}:{line_number}")
        rows.append(row)
    if not rows:
        raise ValueError(f"empty trace: {path}")
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(1, len(rows) + 1)):
        raise ValueError(f"trace steps are not contiguous from one: {path}")
    return rows


def summarize_trace(
    rows: list[dict[str, object]],
    *,
    gamma: float,
    delta: float,
    clip_min: float,
    clip_max: float,
    expected_steps: int,
) -> dict[str, object]:
    schedules = [
        apmpo_feedback_parameters(
            float(row["rl/decoded_exact"]),
            gamma=gamma,
            delta=delta,
            clip_min=clip_min,
            clip_max=clip_max,
        )
        for row in rows
    ]
    summary: dict[str, object] = {
        "rows": len(rows),
        "expected_rows": expected_steps,
        "complete": len(rows) == expected_steps,
        "decoded_exact": _distribution(
            schedule["decoded_exact_mean"] for schedule in schedules
        ),
        "apmpo_p": _distribution(schedule["p"] for schedule in schedules),
        "feedback_stability_score": _distribution(
            schedule["feedback_stability_score"] for schedule in schedules
        ),
        "adaptive_upper_clip": _distribution(
            schedule["adaptive_upper_clip"] for schedule in schedules
        ),
    }
    optional_fields = {
        "holder_cell_log_ratio_std": "rl/holder_cell_log_ratio_std",
        "holder_weight_ess_fraction": "rl/holder_weight_ess_fraction",
        "holder_weight_max": "rl/holder_weight_max",
        "token_clipped_fraction": "rl/token_clipped_fraction",
    }
    for output_name, trace_name in optional_fields.items():
        if all(trace_name in row for row in rows):
            summary[output_name] = _distribution(float(row[trace_name]) for row in rows)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--expected-steps", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--delta", type=float, default=1e-6)
    parser.add_argument("--clip-min", type=float, default=1e-4)
    parser.add_argument("--clip-max", type=float, default=4e-4)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.expected_steps <= 0:
        raise ValueError("expected steps must be positive")
    arm_summaries: dict[str, object] = {}
    for arm in args.arms:
        trace = args.run_root / "arms" / arm / "training_metrics.jsonl"
        if not trace.exists():
            continue
        arm_summaries[arm] = summarize_trace(
            read_trace(trace),
            gamma=args.gamma,
            delta=args.delta,
            clip_min=args.clip_min,
            clip_max=args.clip_max,
            expected_steps=args.expected_steps,
        )
    if not arm_summaries:
        raise FileNotFoundError("no requested HolderPO traces exist")
    payload = {
        "schema_version": 1,
        "diagnostic_only": True,
        "optimizer_updates": 0,
        "reward_source": "decoded_exact_binary_batch_mean",
        "paper": "https://arxiv.org/abs/2605.04066",
        "estimator_warning": (
            "Schedules only; DRM HolderPO clips after aggregation and is not "
            "the paper-faithful PMPO surrogate."
        ),
        "gamma": args.gamma,
        "delta": args.delta,
        "candidate_clip_min": args.clip_min,
        "candidate_clip_max": args.clip_max,
        "arms": arm_summaries,
    }
    output = args.output or args.run_root / "apmpo_trace_diagnostic.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
