from __future__ import annotations

import pytest

from scripts.audit_finetune_input_denoising_endpoint import audit_endpoint


def _report(**metric_overrides: float) -> dict[str, object]:
    metrics = {
        "train/input_denoising_anneal_scale": 0.0,
        "train/input_denoising_effective_clean_probability": 1.0,
        "train/input_denoising_masked_cell_fraction": 0.0,
        "train/input_denoising_reconstruction_weight": 0.0,
        "train/input_denoising_weighted_aux_loss": 0.0,
    }
    metrics.update(metric_overrides)
    return {
        "adaptation": {
            "optimizer_steps": 6250,
            "estimated_target_steps": 6250,
            "last_train_metrics": metrics,
        }
    }


def test_clean_input_endpoint_audit_accepts_exact_final_update() -> None:
    payload = audit_endpoint(_report(), expected_step=6250)
    assert payload["status"] == "pass"
    assert payload["optimizer_step"] == 6250
    assert payload["actual"] == payload["expected"]
    assert payload["metric_keys"]["weighted_aux_loss"] == (
        "train/input_denoising_weighted_aux_loss"
    )


def test_clean_input_endpoint_audit_accepts_current_aux_loss_fallback() -> None:
    report = _report()
    metrics = report["adaptation"]["last_train_metrics"]  # type: ignore[index]
    del metrics["train/input_denoising_weighted_aux_loss"]
    metrics["train/input_denoising_aux_loss"] = 0.0

    payload = audit_endpoint(report, expected_step=6250)

    assert payload["status"] == "pass"
    assert payload["metric_keys"]["weighted_aux_loss"] == (
        "train/input_denoising_aux_loss"
    )


def test_clean_input_endpoint_audit_rejects_nonzero_aux_loss_fallback() -> None:
    report = _report()
    metrics = report["adaptation"]["last_train_metrics"]  # type: ignore[index]
    del metrics["train/input_denoising_weighted_aux_loss"]
    metrics["train/input_denoising_aux_loss"] = 0.001

    with pytest.raises(ValueError, match="endpoint audit failed"):
        audit_endpoint(report, expected_step=6250)


@pytest.mark.parametrize(
    ("metric", "value"),
    (
        ("train/input_denoising_anneal_scale", 0.01),
        ("train/input_denoising_effective_clean_probability", 0.99),
        ("train/input_denoising_masked_cell_fraction", 0.01),
        ("train/input_denoising_reconstruction_weight", 0.001),
        ("train/input_denoising_weighted_aux_loss", 0.001),
    ),
)
def test_clean_input_endpoint_audit_rejects_residual_denoising(
    metric: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match="endpoint audit failed"):
        audit_endpoint(_report(**{metric: value}), expected_step=6250)


def test_clean_input_endpoint_audit_rejects_incomplete_stage() -> None:
    report = _report()
    report["adaptation"]["optimizer_steps"] = 6249  # type: ignore[index]
    with pytest.raises(ValueError, match="endpoint step mismatch"):
        audit_endpoint(report, expected_step=6250)
