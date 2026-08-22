#!/usr/bin/env python3
"""Summarize strict versus historical ARC reward activity from RL telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED = (
    "rl/content_exact_without_shape",
    "rl/strict_exact",
    "rl/exact_all_wrong_group_fraction",
    "rl/exact_mixed_group_fraction",
    "rl/active_group_fraction",
    "rl/cell_accuracy",
    "rl/dimensions",
    "rl/invalid_fraction",
    "train/grad_norm",
)


def summarize_training_metrics(path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("training metrics are empty")
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(steps[0], steps[-1] + 1)):
        raise ValueError("training metrics steps must be contiguous")
    for key in REQUIRED:
        if any(key not in row for row in rows):
            raise ValueError(f"training metrics are missing {key}")

    def mean(key: str) -> float:
        return sum(float(row[key]) for row in rows) / len(rows)

    content = mean("rl/content_exact_without_shape")
    strict = mean("rl/strict_exact")
    dimensions = mean("rl/dimensions")
    invalid = mean("rl/invalid_fraction")
    if strict > content + 1e-9:
        raise ValueError("strict exact rate cannot exceed content-only exact rate")
    false_positive = max(0.0, content - strict)
    return {
        "status": "partial" if steps[0] == 1 else "window",
        "metrics_path": str(path),
        "num_updates": len(rows),
        "first_step": steps[0],
        "last_step": steps[-1],
        "mean_content_only_exact": content,
        "mean_strict_exact": strict,
        "mean_shape_invalid_content_exact": false_positive,
        "shape_invalid_fraction_of_content_exact": (
            false_positive / content if content > 0 else None
        ),
        "updates_with_any_content_exact": sum(
            float(row["rl/content_exact_without_shape"]) > 0 for row in rows
        ),
        "updates_with_any_strict_exact": sum(
            float(row["rl/strict_exact"]) > 0 for row in rows
        ),
        "mean_mode_all_wrong_group_fraction": mean(
            "rl/exact_all_wrong_group_fraction"
        ),
        "mean_mode_mixed_group_fraction": mean("rl/exact_mixed_group_fraction"),
        "mean_shaped_active_group_fraction": mean("rl/active_group_fraction"),
        "mean_cell_accuracy": mean("rl/cell_accuracy"),
        "mean_dimension_match": dimensions,
        "mean_invalid_outside_fraction": invalid,
        "default_reward_weights": {
            "exact": 2.0,
            "dimensions": 0.5,
            "cell_accuracy": 1.0,
            "invalid_fraction": -0.25,
        },
        "mean_historical_content_exact_bonus": 2.0 * content,
        "mean_strict_exact_bonus": 2.0 * strict,
        "mean_dimension_bonus": 0.5 * dimensions,
        "mean_outside_invalid_penalty": -0.25 * invalid,
        "mean_legacy_spatial_reward_term": (
            2.0 * content + 0.5 * dimensions - 0.25 * invalid
        ),
        "mean_strict_spatial_reward_term": (
            2.0 * strict + 0.5 * dimensions - 0.25 * invalid
        ),
        "mean_grad_norm": mean("train/grad_norm"),
        "interpretation": (
            "content-only exact minus strict exact measures shape-invalid "
            "historical verifier activity; group fractions use the arm's "
            "configured reward mode"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize_training_metrics(args.metrics)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
