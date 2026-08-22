#!/usr/bin/env python3
"""Summarize conjoint-denoising training telemetry in fixed step windows.

The input is a JSON list exported from W&B ``Run.history(..., pandas=False)``.
Keeping the aggregation independent of W&B makes the resulting artifact easy
to reproduce and test after the online run has finished.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable


DEFAULT_METRICS = (
    "train/accuracy",
    "train/exact_accuracy",
    "train/shape_accuracy",
    "train/lm_loss",
    "train/q_halt_accuracy",
    "train/q_halt_loss",
    "train/input_denoising_reconstruction_accuracy",
    "train/input_denoising_reconstruction_loss",
    "train/input_denoising_reconstruction_weight",
    "train/input_denoising_weighted_aux_loss",
    "train/input_denoising_masked_cell_fraction",
    "train/lr",
)

DERIVED_METRICS = {"train/input_denoising_weighted_aux_loss"}


def wandb_history_keys() -> list[str]:
    """Return only keys that exist in W&B; derived metrics are local."""

    return ["_step", *(metric for metric in DEFAULT_METRICS if metric not in DERIVED_METRICS)]


def fetch_wandb_history(run: Any, *, samples: int) -> list[dict[str, Any]]:
    """Fetch requested telemetry, tolerating arm-specific absent W&B keys.

    W&B may return an empty history when ``keys`` contains fields that were
    never logged by a run.  That is expected for the matched control, which has
    no input-denoising telemetry.  Retry without an explicit projection so the
    common training metrics remain available; downstream aggregation already
    ignores absent fields.
    """

    rows = run.history(
        samples=samples,
        keys=wandb_history_keys(),
        pandas=False,
    )
    if not rows:
        rows = run.history(samples=samples, pandas=False)
    if not isinstance(rows, list):
        raise ValueError("W&B history must be a list of row objects")
    return rows


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _mean_metrics(rows: Iterable[dict[str, Any]], metrics: Iterable[str]) -> dict[str, float]:
    materialized = list(rows)
    means: dict[str, float] = {}
    for metric in metrics:
        values = [number for row in materialized if (number := _finite_number(row.get(metric))) is not None]
        if values:
            means[metric] = fmean(values)
    return means


def _add_derived_metrics(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    loss = _finite_number(row.get("train/input_denoising_reconstruction_loss"))
    weight = _finite_number(row.get("train/input_denoising_reconstruction_weight"))
    if loss is not None and weight is not None:
        result["train/input_denoising_weighted_aux_loss"] = loss * weight
    return result


def summarize_history(
    rows: Iterable[dict[str, Any]],
    *,
    start_step: int,
    end_step: int | None = None,
    milestone_steps: int = 5_000,
    trailing_steps: int = 1_000,
    step_key: str = "_step",
    metrics: Iterable[str] = DEFAULT_METRICS,
) -> dict[str, Any]:
    """Return fixed-milestone and start/end health statistics.

    A milestone includes telemetry points in ``(left, right]``.  The final
    incomplete milestone is retained and explicitly marked incomplete so an
    early diagnostic cannot be mistaken for a checkpoint result.
    """

    if milestone_steps <= 0 or trailing_steps <= 0:
        raise ValueError("milestone_steps and trailing_steps must be positive")

    usable: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        step = _finite_number(row.get(step_key))
        if (
            step is not None
            and step > start_step
            and (end_step is None or step <= end_step)
        ):
            usable.append((int(step), _add_derived_metrics(row)))
    usable.sort(key=lambda item: item[0])
    if not usable:
        raise ValueError(f"no telemetry rows found after start step {start_step}")

    metric_names = tuple(metrics)
    latest_step = usable[-1][0]
    milestone_rows: list[dict[str, Any]] = []
    left = start_step
    while left < latest_step:
        right = left + milestone_steps
        selected = [row for step, row in usable if left < step <= right]
        if selected:
            milestone_rows.append(
                {
                    "start_exclusive": left,
                    "end_inclusive": min(right, latest_step),
                    "target_end_step": right,
                    "complete": latest_step >= right,
                    "logged_points": len(selected),
                    "means": _mean_metrics(selected, metric_names),
                }
            )
        left = right

    early_limit = min(start_step + trailing_steps, latest_step)
    late_limit = max(start_step, latest_step - trailing_steps)
    early = [row for step, row in usable if start_step < step <= early_limit]
    late = [row for step, row in usable if late_limit < step <= latest_step]

    return {
        "schema_version": 1,
        "start_step": start_step,
        "latest_step": latest_step,
        "logged_points": len(usable),
        "milestone_steps": milestone_steps,
        "trailing_steps": trailing_steps,
        "early_window": {
            "start_exclusive": start_step,
            "end_inclusive": early_limit,
            "logged_points": len(early),
            "means": _mean_metrics(early, metric_names),
        },
        "late_window": {
            "start_exclusive": late_limit,
            "end_inclusive": latest_step,
            "logged_points": len(late),
            "means": _mean_metrics(late, metric_names),
        },
        "milestones": milestone_rows,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", type=Path)
    source.add_argument(
        "--wandb-run-path",
        help="entity/project/run-id path to query through the W&B API",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--end-step", type=int)
    parser.add_argument("--milestone-steps", type=int, default=5_000)
    parser.add_argument("--trailing-steps", type=int, default=1_000)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--wandb-samples", type=int, default=100_000)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.history is not None:
        rows = json.loads(args.history.read_text())
    else:
        import wandb

        run = wandb.Api(timeout=60).run(args.wandb_run_path)
        rows = fetch_wandb_history(run, samples=args.wandb_samples)
    if not isinstance(rows, list):
        raise ValueError("history JSON must contain a list of row objects")
    report = summarize_history(
        rows,
        start_step=args.start_step,
        end_step=args.end_step,
        milestone_steps=args.milestone_steps,
        trailing_steps=args.trailing_steps,
    )
    report["arm"] = args.arm
    report["history_path"] = str(args.history) if args.history is not None else None
    report["wandb_run_path"] = args.wandb_run_path
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
