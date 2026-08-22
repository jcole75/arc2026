#!/usr/bin/env python3
"""Fail closed unless a completed TTT report reached its clean-input endpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Mapping


ENDPOINT_METRIC_KEYS = {
    "anneal_scale": ("train/input_denoising_anneal_scale",),
    "clean_probability": ("train/input_denoising_effective_clean_probability",),
    "masked_cell_fraction": ("train/input_denoising_masked_cell_fraction",),
    "reconstruction_weight": ("train/input_denoising_reconstruction_weight",),
    # Newer loss wrappers expose the already weighted value. Historical and
    # current finetune reports may expose only the endpoint auxiliary loss;
    # at a zero reconstruction weight, requiring that raw value to be finite
    # and zero is a conservative proof of the same endpoint invariant.
    "weighted_aux_loss": (
        "train/input_denoising_weighted_aux_loss",
        "train/input_denoising_aux_loss",
    ),
}


def _finite_scalar(metrics: Mapping[str, object], key: str) -> float:
    if key not in metrics:
        raise KeyError(f"final TTT metrics are missing {key}")
    value = float(metrics[key])
    if not math.isfinite(value):
        raise ValueError(f"final TTT metric {key} is not finite: {value}")
    return value


def _finite_scalar_from_candidates(
    metrics: Mapping[str, object], keys: tuple[str, ...]
) -> tuple[float, str]:
    for key in keys:
        if key in metrics:
            return _finite_scalar(metrics, key), key
    raise KeyError(
        "final TTT metrics are missing every accepted endpoint key: "
        + ", ".join(keys)
    )


def audit_endpoint(
    report: Mapping[str, object],
    *,
    expected_step: int,
    tolerance: float = 1e-8,
) -> dict[str, object]:
    if expected_step <= 0:
        raise ValueError("expected step must be positive")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    adaptation = report.get("adaptation")
    if not isinstance(adaptation, Mapping):
        raise ValueError("finetune report is missing adaptation metadata")
    optimizer_steps = int(adaptation.get("optimizer_steps", -1))
    target_steps = int(adaptation.get("estimated_target_steps", -1))
    if optimizer_steps != expected_step or target_steps != expected_step:
        raise ValueError(
            "TTT endpoint step mismatch: "
            f"optimizer={optimizer_steps} target={target_steps} "
            f"expected={expected_step}"
        )
    metrics = adaptation.get("last_train_metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("finetune report is missing final training metrics")
    selected = {
        name: _finite_scalar_from_candidates(metrics, keys)
        for name, keys in ENDPOINT_METRIC_KEYS.items()
    }
    actual = {name: value for name, (value, _key) in selected.items()}
    metric_keys = {name: key for name, (_value, key) in selected.items()}
    expected = {
        "anneal_scale": 0.0,
        "clean_probability": 1.0,
        "masked_cell_fraction": 0.0,
        "reconstruction_weight": 0.0,
        "weighted_aux_loss": 0.0,
    }
    failures = {
        name: {"actual": actual[name], "expected": value}
        for name, value in expected.items()
        if abs(actual[name] - value) > tolerance
    }
    if failures:
        raise ValueError(f"TTT clean-input endpoint audit failed: {failures}")
    return {
        "schema_version": 1,
        "status": "pass",
        "optimizer_step": optimizer_steps,
        "estimated_target_steps": target_steps,
        "endpoint_semantics": (
            "clean query inputs, zero input-denoising auxiliary, then clean AIRV"
        ),
        "accepted_metric_keys": ENDPOINT_METRIC_KEYS,
        "metric_keys": metric_keys,
        "actual": actual,
        "expected": expected,
        "tolerance": tolerance,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    payload = audit_endpoint(
        report,
        expected_step=args.expected_step,
        tolerance=args.tolerance,
    )
    payload["report"] = str(args.report.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
