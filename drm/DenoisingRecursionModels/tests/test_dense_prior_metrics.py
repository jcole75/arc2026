from types import SimpleNamespace

from models.losses import (
    ACTLossHead,
    ACTLossHeadV2,
    dense_prior_diagnostics,
)
import pytest
import torch
from torch import nn


ALL_DENSE_DIAGNOSTICS = {
    "dense_source_fusion_residual_rms": 0.1,
    "dense_source_fusion_injection_rms_ratio": 0.2,
    "dense_grid_rope_gate": -0.3,
    "dense_grid_rope_gate_abs": 0.4,
    "dense_edit_prior_gate_abs": 0.5,
    "dense_edit_prior_prior_rms": 0.6,
    "dense_edit_prior_seen_row_fraction": 0.7,
    "dense_edit_prior_query_seen_transition_fraction": 0.8,
    "dense_edit_prior_query_copy_fallback_fraction": 0.9,
    "dense_local_contrast_gate": -0.1,
    "dense_local_contrast_gate_abs": 0.11,
    "dense_local_contrast_contrast_rms": 0.12,
    "dense_local_contrast_residual_rms": 0.13,
    "dense_local_contrast_residual_rms_ratio": 0.14,
    "dense_input_shape_prior_gate": -0.15,
    "dense_input_shape_prior_gate_abs": 0.16,
    "dense_input_shape_prior_prior_rms": 0.17,
    "dense_input_shape_prior_input_eos_fraction": 0.18,
    "dense_input_shape_prior_input_interior_fraction": 0.19,
}


def test_dense_prior_diagnostics_are_detached_and_batch_weighted() -> None:
    outputs = {
        name: torch.tensor(value, requires_grad=True)
        for name, value in ALL_DENSE_DIAGNOSTICS.items()
    }
    labels = torch.tensor(
        [
            [2, 3, 4, 5],
            [-100, -100, -100, -100],
            [6, 7, 8, 9],
        ]
    )

    metrics = dense_prior_diagnostics(outputs, {"labels": labels})

    assert metrics.keys() == ALL_DENSE_DIAGNOSTICS.keys()
    for name, value in ALL_DENSE_DIAGNOSTICS.items():
        assert metrics[name].item() == pytest.approx(2 * value)
        assert not metrics[name].requires_grad


def test_dense_prior_diagnostics_are_optional() -> None:
    assert dense_prior_diagnostics({}, {}) == {}


def test_dense_prior_diagnostics_reject_non_scalar_output() -> None:
    outputs = {
        "dense_grid_rope_gate": torch.tensor([0.1, 0.2]),
    }

    with pytest.raises(ValueError, match="must be scalar"):
        dense_prior_diagnostics(
            outputs,
            {"inputs": torch.zeros(2, 4, dtype=torch.long)},
        )


class _FakeLossModel(nn.Module):
    def __init__(self, *, version: int):
        super().__init__()
        self.version = version
        self.config = SimpleNamespace(
            eos_loss_weight=1.0,
            pad_loss_weight=0.0,
            routed_intermediate_loss_weight=0.0,
        )

    def forward(self, **_kwargs):
        labels = torch.tensor(
            [
                [2, 2, 2, 2],
                [3, 3, 3, 3],
            ]
        )
        active_batch = {
            "labels": labels,
            "inputs": labels,
        }
        outputs = {
            "logits": torch.zeros(
                2,
                4,
                12,
                requires_grad=True,
            ),
            "q_halt_logits": torch.zeros(2, requires_grad=True),
            "dense_grid_rope_gate": torch.tensor(
                0.25,
                requires_grad=True,
            ),
        }
        if self.version == 1:
            carry = SimpleNamespace(
                current_data=active_batch,
                halted=torch.ones(2, dtype=torch.bool),
                steps=torch.ones(2),
            )
        else:
            carry = SimpleNamespace(
                active_batch=active_batch,
                is_halted=torch.ones(2, dtype=torch.bool),
                step_count=torch.ones(2),
            )
        return carry, outputs


@pytest.mark.parametrize(
    ("loss_head_type", "version"),
    (
        (ACTLossHead, 1),
        (ACTLossHeadV2, 2),
    ),
)
def test_loss_heads_include_dense_prior_diagnostics(
    loss_head_type,
    version: int,
) -> None:
    loss_head = loss_head_type(
        _FakeLossModel(version=version),
        loss_type="stablemax_cross_entropy",
    )

    _carry, loss, metrics, _outputs, _halted = loss_head(return_keys=())

    assert loss.requires_grad
    assert metrics["count"].item() == 2
    assert metrics["dense_grid_rope_gate"].item() == pytest.approx(0.5)
    assert not metrics["dense_grid_rope_gate"].requires_grad
