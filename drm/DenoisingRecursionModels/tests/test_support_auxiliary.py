from __future__ import annotations

import torch

from pretrain import support_aux_warmup_fraction
from models.support_auxiliary import (
    _off_diagonal,
    _off_diagonal_covariance_square_sum,
    supervised_contrastive_support_loss,
    vicreg_support_loss,
)


def test_support_auxiliary_ramp_can_start_at_a_resumed_step() -> None:
    assert support_aux_warmup_fraction(99_999, start_step=100_000, warmup_steps=2_000) == 0
    assert support_aux_warmup_fraction(100_000, start_step=100_000, warmup_steps=2_000) == 0
    assert support_aux_warmup_fraction(101_000, start_step=100_000, warmup_steps=2_000) == 0.5
    assert support_aux_warmup_fraction(102_000, start_step=100_000, warmup_steps=2_000) == 1


def test_vicreg_prefers_matching_views_and_backpropagates() -> None:
    torch.manual_seed(3)
    first = torch.randn(12, 16, requires_grad=True)
    matching = first.detach().clone().requires_grad_(True)
    mismatched = torch.flip(matching.detach(), dims=(0,))

    matching_loss, diagnostics = vicreg_support_loss(first, matching)
    mismatched_loss, _ = vicreg_support_loss(first.detach(), mismatched)

    assert matching_loss < mismatched_loss
    assert diagnostics["invariance_loss"] < 1e-6
    matching_loss.backward()
    assert first.grad is not None
    assert matching.grad is not None


def test_vicreg_penalizes_collapsed_batch_variance() -> None:
    collapsed = torch.ones(8, 12, requires_grad=True)
    loss, diagnostics = vicreg_support_loss(collapsed, collapsed.clone())

    assert diagnostics["variance_loss"] > 0.9
    assert torch.isfinite(loss)


def test_sample_space_covariance_matches_feature_space_value_and_gradient() -> None:
    torch.manual_seed(11)
    sample_leaf = torch.randn(7, 31, dtype=torch.float64, requires_grad=True)
    feature_leaf = sample_leaf.detach().clone().requires_grad_(True)
    sample_space = sample_leaf - sample_leaf.mean(dim=0)
    feature_space = feature_leaf - feature_leaf.mean(dim=0)

    optimized = _off_diagonal_covariance_square_sum(sample_space)
    covariance = feature_space.T @ feature_space / (feature_space.shape[0] - 1)
    reference = _off_diagonal(covariance).square().sum()

    assert torch.allclose(optimized, reference, atol=1e-10, rtol=1e-10)
    optimized.backward()
    reference.backward()
    assert torch.allclose(
        sample_leaf.grad,
        feature_leaf.grad,
        atol=1e-10,
        rtol=1e-10,
    )


def test_covariance_uses_feature_space_fallback() -> None:
    torch.manual_seed(17)
    centered = torch.randn(16, 5, dtype=torch.float64)
    centered = centered - centered.mean(dim=0)
    covariance = centered.T @ centered / (centered.shape[0] - 1)

    optimized = _off_diagonal_covariance_square_sum(centered)
    reference = _off_diagonal(covariance).square().sum()

    assert torch.allclose(optimized, reference, atol=1e-12, rtol=1e-12)


def test_supervised_contrastive_uses_same_family_rows_as_positives() -> None:
    first = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
        ],
        requires_grad=True,
    )
    identifiers = torch.tensor([10, 10, 20, 20])
    matching = first.detach().clone().requires_grad_(True)
    mismatched = matching.detach()[torch.tensor([2, 3, 0, 1])]

    matching_loss, diagnostics = supervised_contrastive_support_loss(
        first, matching, identifiers, temperature=0.1
    )
    mismatched_loss, _ = supervised_contrastive_support_loss(
        first.detach(), mismatched, identifiers, temperature=0.1
    )

    assert matching_loss < mismatched_loss
    assert diagnostics["positive_cosine"] > diagnostics["negative_cosine"]
    matching_loss.backward()
    assert first.grad is not None
    assert matching.grad is not None
