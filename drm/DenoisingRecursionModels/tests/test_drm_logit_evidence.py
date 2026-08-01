from __future__ import annotations

from models.losses import stablemax_cross_entropy
from pretrain import (
    _recompute_drm_readout_metrics,
    _update_drm_logit_evidence,
)
import pytest
import torch


def test_zero_weight_preserves_logits_exactly() -> None:
    logits = torch.tensor(
        [[[2.0, -1.0, 0.5], [0.25, 0.5, -0.75]]],
        dtype=torch.float32,
    )

    combined, evidence, mass = _update_drm_logit_evidence(
        logits,
        None,
        0.0,
        decay=1.0,
        weight=0.0,
    )

    assert torch.equal(combined, logits)
    assert evidence.shape == logits.shape
    assert mass == 1.0


def test_consensus_can_retain_an_earlier_stable_hypothesis() -> None:
    early_logits = torch.tensor([[[4.0, 0.0]]])
    late_logits = torch.tensor([[[0.0, 1.0]]])

    _early_combined, evidence, mass = _update_drm_logit_evidence(
        early_logits,
        None,
        0.0,
        decay=1.0,
        weight=1.0,
    )
    combined, evidence, mass = _update_drm_logit_evidence(
        late_logits,
        evidence,
        mass,
        decay=1.0,
        weight=1.0,
    )

    assert late_logits.argmax(dim=-1).item() == 1
    assert combined.argmax(dim=-1).item() == 0
    assert evidence.shape == late_logits.shape
    assert mass == 2.0


@pytest.mark.parametrize(
    ("decay", "weight", "match"),
    (
        (-0.1, 1.0, "decay"),
        (1.1, 1.0, "decay"),
        (1.0, -0.1, "weight"),
    ),
)
def test_invalid_evidence_controls_fail(
    decay: float,
    weight: float,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _update_drm_logit_evidence(
            torch.zeros(1, 2, 3),
            None,
            0.0,
            decay=decay,
            weight=weight,
        )


def test_evidence_shape_must_match_logits() -> None:
    with pytest.raises(ValueError, match="shape"):
        _update_drm_logit_evidence(
            torch.zeros(1, 2, 3),
            torch.zeros(1, 1, 3),
            1.0,
            decay=0.5,
            weight=1.0,
        )


def test_evidence_readout_recomputes_accuracy_and_loss_metrics() -> None:
    logits = torch.tensor(
        [
            [
                [5.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [5.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
            ]
        ]
    )
    stale_metrics = {
        "count": torch.tensor(1),
        "accuracy": torch.tensor(0.0),
        "exact_accuracy": torch.tensor(1),
        "shape_accuracy": torch.tensor(1),
        "lm_loss": torch.tensor(99.0),
        "pad_lm_loss": torch.tensor(99.0),
    }
    batch = {
        "labels": torch.tensor([[0, 1, 2, 1]]),
        "label_padding_mask": torch.zeros(1, 4, dtype=torch.bool),
    }

    metrics, predictions = _recompute_drm_readout_metrics(
        stale_metrics,
        {"logits": logits, "preds": torch.full((1, 4), 2)},
        batch,
        loss_fn=stablemax_cross_entropy,
        eos_loss_weight=1.0,
        pad_loss_weight=1.0,
    )

    assert metrics["accuracy"].item() == pytest.approx(0.75)
    assert metrics["exact_accuracy"].item() == 0
    assert metrics["shape_accuracy"].item() == 0
    assert metrics["lm_loss"].item() == pytest.approx(
        predictions["per_example_lm_loss"].sum().item()
    )
    assert metrics["lm_loss"].item() != 99.0
    assert metrics["pad_lm_loss"].item() == 0.0
    assert metrics["pre_evidence_accuracy"].item() == 0.0
    assert metrics["pre_evidence_lm_loss"].item() == 99.0
    assert metrics["evidence_accuracy"].item() == pytest.approx(0.75)
    assert metrics["evidence_lm_loss"].item() == pytest.approx(
        metrics["lm_loss"].item()
    )
    torch.testing.assert_close(
        predictions["preds"],
        torch.tensor([[0, 1, 0, 1]]),
    )
