#!/usr/bin/env python3
"""Summarize exact and shaped GRPO advantage collapse from durable telemetry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
from typing import Iterable


GEPO_FRACTION_KEYS = (
    "rl/gepo_low_entropy_group_fraction",
    "rl/gepo_high_entropy_group_fraction",
    "rl/gepo_eligible_action_fraction",
    "rl/gepo_eligible_advantage_abs_fraction",
    "rl/gepo_exact_mixed_group_fraction",
    "rl/gepo_exact_mixed_eligible_advantage_abs_fraction",
)
GEPO_FINITE_KEYS = (
    "rl/gepo_group_entropy_mean",
    "rl/gepo_group_entropy_std",
    "rl/gepo_group_entropy_min",
    "rl/gepo_group_entropy_max",
    "rl/gepo_group_entropy_cv",
    "rl/gepo_low_entropy_threshold",
    "rl/gepo_high_entropy_threshold",
    "rl/gepo_exact_mixed_entropy_mean",
    "rl/gepo_exact_mixed_entropy_std",
)
TACO_FRACTION_KEYS = (
    "rl/taco_positive_action_fraction",
    "rl/taco_risky_selected_action_fraction",
    "rl/taco_risky_positive_action_fraction",
    "rl/taco_positive_advantage_mass_risky_fraction",
    "rl/taco_positive_weight_mean",
    "rl/taco_risky_weight_mean",
    "rl/taco_minimum_weight",
    "rl/taco_positive_sample_probability_mean",
    "rl/taco_risky_sample_probability_mean",
)
TACO_FINITE_KEYS = (
    "rl/taco_positive_entropy_mean",
    "rl/taco_risky_entropy_mean",
)


def _bounded(value: object, *, key: str, line_number: int) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"line {line_number}: {key} must be finite in [0, 1]")
    return number


def _finite(value: object, *, key: str, line_number: int) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"line {line_number}: {key} must be finite")
    return number


def load_metric_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen_steps: set[int] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: telemetry row must be an object")
        step = row.get("step")
        if not isinstance(step, int) or step <= 0:
            raise ValueError(f"line {line_number}: step must be a positive integer")
        if step in seen_steps:
            raise ValueError(f"line {line_number}: duplicate step {step}")
        seen_steps.add(step)

        direct = row.get("rl/exact_advantage_collapse_rate")
        wrong = row.get("rl/exact_all_wrong_group_fraction")
        correct = row.get("rl/exact_all_correct_group_fraction")
        derived = None
        if wrong is not None or correct is not None:
            if wrong is None or correct is None:
                raise ValueError(
                    f"line {line_number}: exact collapse components are incomplete"
                )
            derived = _bounded(
                wrong, key="rl/exact_all_wrong_group_fraction", line_number=line_number
            ) + _bounded(
                correct,
                key="rl/exact_all_correct_group_fraction",
                line_number=line_number,
            )
            if derived > 1.0 + 1e-6:
                raise ValueError(
                    f"line {line_number}: exact collapse components exceed one"
                )
        if direct is not None:
            direct_value = _bounded(
                direct,
                key="rl/exact_advantage_collapse_rate",
                line_number=line_number,
            )
            if derived is not None and not math.isclose(
                direct_value, derived, abs_tol=1e-6
            ):
                raise ValueError(
                    f"line {line_number}: direct and derived exact collapse disagree"
                )
            row["_exact_acr"] = direct_value
        elif derived is not None:
            row["_exact_acr"] = min(1.0, derived)

        if "rl/shaped_advantage_collapse_rate" in row:
            row["_shaped_acr"] = _bounded(
                row["rl/shaped_advantage_collapse_rate"],
                key="rl/shaped_advantage_collapse_rate",
                line_number=line_number,
            )
        if "rl/active_group_fraction" in row:
            row["_post_credit_active"] = _bounded(
                row["rl/active_group_fraction"],
                key="rl/active_group_fraction",
                line_number=line_number,
            )
        for key in (*GEPO_FRACTION_KEYS, *TACO_FRACTION_KEYS):
            if key in row:
                row[key] = _bounded(row[key], key=key, line_number=line_number)
        for key in (*GEPO_FINITE_KEYS, *TACO_FINITE_KEYS):
            if key in row:
                row[key] = _finite(row[key], key=key, line_number=line_number)
        rows.append(row)
    if not rows:
        raise ValueError("telemetry file contains no rows")
    rows.sort(key=lambda row: int(row["step"]))
    return rows


def _series_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    window = min(100, len(values))
    ordered = sorted(values)
    p90_index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return {
        "count": len(values),
        "mean": fmean(values),
        "median": median(values),
        "minimum": min(values),
        "maximum": max(values),
        "p90": ordered[p90_index],
        "first_100_mean": fmean(values[:window]),
        "last_100_mean": fmean(values[-window:]),
    }


def _values(rows: Iterable[dict[str, object]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if key in row]


def summarize_advantage_collapse(rows: list[dict[str, object]]) -> dict[str, object]:
    gepo_series = {
        key.removeprefix("rl/gepo_"): _series_summary(_values(rows, key))
        for key in (*GEPO_FINITE_KEYS, *GEPO_FRACTION_KEYS)
    }
    gepo_gate_rows = [
        row
        for row in rows
        if all(
            key in row
            for key in (
                "rl/gepo_group_entropy_cv",
                "rl/gepo_exact_mixed_group_fraction",
                "rl/gepo_exact_mixed_eligible_advantage_abs_fraction",
            )
        )
    ]
    gate_criteria = {
        "minimum_observed_steps": len(gepo_gate_rows) >= 25,
        "median_group_entropy_cv_at_least_0_10": (
            median(
                float(row["rl/gepo_group_entropy_cv"])
                for row in gepo_gate_rows
            )
            >= 0.10
            if gepo_gate_rows
            else False
        ),
        "median_exact_mixed_group_fraction_at_least_0_10": (
            median(
                float(row["rl/gepo_exact_mixed_group_fraction"])
                for row in gepo_gate_rows
            )
            >= 0.10
            if gepo_gate_rows
            else False
        ),
        "median_exact_mixed_eligible_advantage_abs_fraction_at_least_0_20": (
            median(
                float(
                    row[
                        "rl/gepo_exact_mixed_eligible_advantage_abs_fraction"
                    ]
                )
                for row in gepo_gate_rows
            )
            >= 0.20
            if gepo_gate_rows
            else False
        ),
    }
    if not gepo_gate_rows:
        gepo_status = "unavailable"
    elif len(gepo_gate_rows) < 25:
        gepo_status = "insufficient_data"
    elif all(gate_criteria.values()):
        gepo_status = "promote_matched_ablation"
    else:
        gepo_status = "do_not_promote"

    taco_series = {
        key.removeprefix("rl/taco_"): _series_summary(_values(rows, key))
        for key in (*TACO_FINITE_KEYS, *TACO_FRACTION_KEYS)
    }
    taco_gate_rows = [
        row
        for row in rows
        if all(
            key in row
            for key in (
                "rl/taco_risky_positive_action_fraction",
                "rl/taco_positive_advantage_mass_risky_fraction",
            )
        )
    ]
    taco_gate_criteria = {
        "minimum_observed_steps": len(taco_gate_rows) >= 25,
        "median_risky_positive_action_fraction_at_least_0_01": (
            median(
                float(row["rl/taco_risky_positive_action_fraction"])
                for row in taco_gate_rows
            )
            >= 0.01
            if taco_gate_rows
            else False
        ),
        "median_positive_advantage_mass_risky_fraction_at_least_0_01": (
            median(
                float(
                    row[
                        "rl/taco_positive_advantage_mass_risky_fraction"
                    ]
                )
                for row in taco_gate_rows
            )
            >= 0.01
            if taco_gate_rows
            else False
        ),
    }
    if not taco_gate_rows:
        taco_status = "unavailable"
    elif len(taco_gate_rows) < 25:
        taco_status = "insufficient_data"
    elif all(taco_gate_criteria.values()):
        taco_status = "promote_matched_factorial"
    else:
        taco_status = "do_not_promote"

    return {
        "algorithm": "drm_advantage_collapse_audit_v1",
        "steps": len(rows),
        "first_step": int(rows[0]["step"]),
        "last_step": int(rows[-1]["step"]),
        "exact_advantage_collapse_rate": _series_summary(
            _values(rows, "_exact_acr")
        ),
        "shaped_advantage_collapse_rate": _series_summary(
            _values(rows, "_shaped_acr")
        ),
        "post_credit_active_group_fraction": _series_summary(
            _values(rows, "_post_credit_active")
        ),
        "gepo_group_entropy_diagnostic": {
            "protocol": (
                "fixed-boundary sampled-token NLL proxy; excludes the "
                "Plackett-Luce remasking action"
            ),
            "series": gepo_series,
            "promotion_gate": {
                "status": gepo_status,
                "observed_steps": len(gepo_gate_rows),
                "criteria": gate_criteria,
                "effect": (
                    "licenses one matched GEPO ablation; never selects a "
                    "checkpoint or changes the current run"
                ),
            },
        },
        "taco_positive_credit_diagnostic": {
            "protocol": (
                "sampled-action surprisal minus legal-vocabulary entropy; "
                "alpha 0.01 and suppression 0.9; telemetry only"
            ),
            "series": taco_series,
            "promotion_gate": {
                "status": taco_status,
                "observed_steps": len(taco_gate_rows),
                "criteria": taco_gate_criteria,
                "effect": (
                    "licenses one matched scalar/Lp-Reg/TACO/factorial; "
                    "never changes the current run"
                ),
            },
        },
        "interpretation": {
            "exact": "all-wrong plus all-correct physical rollout groups",
            "shaped": "zero-variance continuous ARC reward before cross-view credit",
            "post_credit_active": "activity after the configured view-credit estimator",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("training_metrics", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = summarize_advantage_collapse(load_metric_rows(args.training_metrics))
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
