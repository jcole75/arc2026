from __future__ import annotations

import pytest
from scripts.audit_finetune_input_denoising_fixed_endpoint import (
    audit_fixed_endpoint,
)


def _report(**metric_overrides: float) -> dict[str, object]:
    metrics = {
        "train/input_denoising_anneal_scale": 1.0,
        "train/input_denoising_effective_clean_probability": 0.5,
        "train/input_denoising_masked_cell_fraction": 0.05,
        "train/input_denoising_reconstruction_weight": 0.03,
        "train/input_denoising_reconstruction_loss": 0.4,
        "train/input_denoising_reconstruction_accuracy": 0.9,
        "train/input_denoising_aux_loss": 0.012,
    }
    metrics.update(metric_overrides)
    return {
        "adaptation": {
            "optimizer_steps": 6250,
            "estimated_target_steps": 6250,
            "config": {
                "arch": {
                    "input_denoising": True,
                    "input_denoising_aux_weight": 0.03,
                    "input_denoising_clean_probability": 0.5,
                    "input_denoising_anneal_start_fraction": 1.0,
                    "input_denoising_anneal_end_fraction": 1.0,
                }
            },
            "last_train_metrics": metrics,
        }
    }


def test_fixed_endpoint_audit_accepts_active_denoising() -> None:
    payload = audit_fixed_endpoint(_report(), expected_step=6250)

    assert payload["status"] == "pass"
    assert payload["actual"]["masked_cell_fraction"] == 0.05
    assert payload["metric_keys"]["weighted_aux_loss"] == (
        "train/input_denoising_aux_loss"
    )


@pytest.mark.parametrize(
    ("metric", "value"),
    (
        ("train/input_denoising_anneal_scale", 0.9),
        ("train/input_denoising_effective_clean_probability", 1.0),
        ("train/input_denoising_masked_cell_fraction", 0.0),
        ("train/input_denoising_reconstruction_weight", 0.0),
        ("train/input_denoising_reconstruction_loss", 0.0),
        ("train/input_denoising_aux_loss", 0.0),
    ),
)
def test_fixed_endpoint_audit_rejects_inactive_denoising(
    metric: str, value: float
) -> None:
    with pytest.raises(ValueError, match="endpoint audit failed"):
        audit_fixed_endpoint(_report(**{metric: value}), expected_step=6250)


def test_fixed_endpoint_audit_rejects_clean_config() -> None:
    report = _report()
    arch = report["adaptation"]["config"]["arch"]  # type: ignore[index]
    arch["input_denoising_clean_probability"] = 1.0

    with pytest.raises(ValueError, match="config audit failed"):
        audit_fixed_endpoint(report, expected_step=6250)


def test_fixed_endpoint_audit_rejects_incomplete_stage() -> None:
    report = _report()
    report["adaptation"]["optimizer_steps"] = 6249  # type: ignore[index]

    with pytest.raises(ValueError, match="endpoint step mismatch"):
        audit_fixed_endpoint(report, expected_step=6250)
