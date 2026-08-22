#!/usr/bin/env python3
"""Summarize a matched scalar-versus-row-credit DRM-RL training trace."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def _load(path: Path, expected_steps: int) -> list[dict[str, float]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(1, expected_steps + 1)):
        raise ValueError(f"{path}: expected contiguous steps 1..{expected_steps}, got {steps[:3]}..{steps[-3:]}")
    return rows


def _series(rows: list[dict[str, float]], key: str) -> list[float]:
    values = [float(row[key]) for row in rows]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"non-finite metric: {key}")
    return values


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": fmean(values),
        "min": min(values),
        "max": max(values),
        "last": values[-1],
    }


def summarize(
    control_path: Path,
    treatment_path: Path,
    *,
    expected_steps: int,
) -> dict[str, object]:
    control = _load(control_path, expected_steps)
    treatment = _load(treatment_path, expected_steps)
    row_active = _series(treatment, "rl/row_exact_active_row_fraction")
    row_loss = _series(treatment, "rl/row_exact_policy_loss")
    if fmean(row_active) <= 0 or not any(abs(value) > 0 for value in row_loss):
        raise ValueError("row-credit treatment is inactive")

    common = (
        "rl/reward",
        "rl/exact",
        "rl/cell_accuracy",
        "rl/active_group_fraction",
        "train/grad_norm",
        "train/steps_per_second",
    )
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "pass",
        "expected_steps": expected_steps,
        "control_metrics": {},
        "treatment_metrics": {},
        "treatment_minus_control_mean": {},
        "row_credit": {
            "active_row_fraction": _summary(row_active),
            "policy_loss": _summary(row_loss),
            "correct_fraction": _summary(_series(treatment, "rl/row_exact_correct_fraction")),
            "nonzero_loss_updates": sum(abs(value) > 0 for value in row_loss),
        },
    }
    for key in common:
        control_values = _series(control, key)
        treatment_values = _series(treatment, key)
        result["control_metrics"][key] = _summary(control_values)  # type: ignore[index]
        result["treatment_metrics"][key] = _summary(treatment_values)  # type: ignore[index]
        result["treatment_minus_control_mean"][key] = fmean(  # type: ignore[index]
            treatment_value - control_value
            for control_value, treatment_value in zip(control_values, treatment_values)
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--expected-steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = summarize(args.control, args.treatment, expected_steps=args.expected_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
