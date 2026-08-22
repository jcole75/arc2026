#!/usr/bin/env python3
"""Fail closed unless TTT ended with fixed, active input denoising."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path


METRIC_KEYS = {
    "anneal_scale": "train/input_denoising_anneal_scale",
    "clean_probability": "train/input_denoising_effective_clean_probability",
    "masked_cell_fraction": "train/input_denoising_masked_cell_fraction",
    "reconstruction_weight": "train/input_denoising_reconstruction_weight",
    "reconstruction_loss": "train/input_denoising_reconstruction_loss",
    "reconstruction_accuracy": "train/input_denoising_reconstruction_accuracy",
}
AUX_LOSS_KEYS = (
    "train/input_denoising_weighted_aux_loss",
    "train/input_denoising_aux_loss",
)


def _mapping(parent: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"finetune report is missing {key} metadata")
    return value


def _finite(metrics: Mapping[str, object], key: str) -> float:
    if key not in metrics:
        raise KeyError(f"final TTT metrics are missing {key}")
    value = float(metrics[key])
    if not math.isfinite(value):
        raise ValueError(f"final TTT metric {key} is not finite: {value}")
    return value


def audit_fixed_endpoint(  # noqa: PLR0912
    report: Mapping[str, object],
    *,
    expected_step: int,
    expected_aux_weight: float = 0.03,
    expected_clean_probability: float = 0.5,
    tolerance: float = 1e-8,
) -> dict[str, object]:
    """Verify that a fixed-denoising TTT control remained active at its endpoint."""
    if expected_step <= 0:
        raise ValueError("expected step must be positive")
    for name, value in (
        ("expected_aux_weight", expected_aux_weight),
        ("expected_clean_probability", expected_clean_probability),
        ("tolerance", tolerance),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if expected_aux_weight <= 0:
        raise ValueError("expected auxiliary weight must be positive")
    if not 0 <= expected_clean_probability < 1:
        raise ValueError("expected clean probability must be in [0, 1)")
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")

    adaptation = _mapping(report, "adaptation")
    optimizer_steps = int(adaptation.get("optimizer_steps", -1))
    target_steps = int(adaptation.get("estimated_target_steps", -1))
    if optimizer_steps != expected_step or target_steps != expected_step:
        raise ValueError(
            "TTT endpoint step mismatch: "
            f"optimizer={optimizer_steps} target={target_steps} "
            f"expected={expected_step}"
        )

    config = _mapping(adaptation, "config")
    arch = _mapping(config, "arch")
    expected_config = {
        "input_denoising": True,
        "input_denoising_aux_weight": expected_aux_weight,
        "input_denoising_clean_probability": expected_clean_probability,
        "input_denoising_anneal_start_fraction": 1.0,
        "input_denoising_anneal_end_fraction": 1.0,
    }
    config_failures: dict[str, object] = {}
    for key, expected in expected_config.items():
        actual = arch.get(key)
        if isinstance(expected, bool):
            matches = actual is expected
        else:
            try:
                matches = math.isclose(
                    float(actual), float(expected), rel_tol=0, abs_tol=tolerance
                )
            except (TypeError, ValueError):
                matches = False
        if not matches:
            config_failures[key] = {"actual": actual, "expected": expected}
    if config_failures:
        raise ValueError(
            f"TTT fixed-denoising config audit failed: {config_failures}"
        )

    metrics = _mapping(adaptation, "last_train_metrics")
    actual = {name: _finite(metrics, key) for name, key in METRIC_KEYS.items()}
    aux_key = next((key for key in AUX_LOSS_KEYS if key in metrics), None)
    if aux_key is None:
        raise KeyError(
            "final TTT metrics are missing every accepted auxiliary loss key: "
            + ", ".join(AUX_LOSS_KEYS)
        )
    actual["weighted_aux_loss"] = _finite(metrics, aux_key)

    exact_expected = {
        "anneal_scale": 1.0,
        "clean_probability": expected_clean_probability,
        "reconstruction_weight": expected_aux_weight,
    }
    metric_failures = {
        name: {"actual": actual[name], "expected": expected}
        for name, expected in exact_expected.items()
        if not math.isclose(
            actual[name], expected, rel_tol=0, abs_tol=tolerance
        )
    }
    positive_metrics = (
        "masked_cell_fraction",
        "reconstruction_loss",
        "weighted_aux_loss",
    )
    metric_failures.update(
        {
            name: {"actual": actual[name], "expected": "> 0"}
            for name in positive_metrics
            if actual[name] <= 0
        }
    )
    reconstruction_accuracy = actual["reconstruction_accuracy"]
    if not 0 <= reconstruction_accuracy <= 1:
        metric_failures["reconstruction_accuracy"] = {
            "actual": reconstruction_accuracy,
            "expected": "in [0, 1]",
        }
    if metric_failures:
        raise ValueError(
            f"TTT fixed-denoising endpoint audit failed: {metric_failures}"
        )

    return {
        "schema_version": 1,
        "status": "pass",
        "optimizer_step": optimizer_steps,
        "estimated_target_steps": target_steps,
        "endpoint_semantics": (
            "fixed input corruption and reconstruction remain active at the "
            "end of TTT; subsequent clean-input inference intentionally "
            "measures the train/inference mismatch"
        ),
        "config": {key: arch[key] for key in expected_config},
        "metric_keys": {**METRIC_KEYS, "weighted_aux_loss": aux_key},
        "actual": actual,
        "exact_expected": exact_expected,
        "positive_metrics": list(positive_metrics),
        "tolerance": tolerance,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--expected-aux-weight", type=float, default=0.03)
    parser.add_argument("--expected-clean-probability", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    payload = audit_fixed_endpoint(
        report,
        expected_step=args.expected_step,
        expected_aux_weight=args.expected_aux_weight,
        expected_clean_probability=args.expected_clean_probability,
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
