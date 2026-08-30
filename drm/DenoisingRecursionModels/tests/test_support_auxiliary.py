from __future__ import annotations

import pytest
import torch

from pretrain import support_aux_warmup_fraction
from models.support_auxiliary import (
    _off_diagonal,
    _off_diagonal_covariance_square_sum,
    gradient_agreement_statistics,
    sparse_memory_router_regularization,
    spectral_effective_rank_loss,
    mean_representations_by_identifier,
    orthogonal_project_gradient,
    task_prototype_bank_representations,
    supervised_contrastive_support_loss,
    vicreg_support_loss,
)


def test_gradient_agreement_statistics_distinguishes_shared_and_one_sided() -> None:
    first = [torch.tensor([1.0, 0.0]), torch.tensor([3.0]), None]
    second = [torch.tensor([-1.0, 0.0]), None, torch.tensor([4.0])]

    diagnostics = gradient_agreement_statistics(first, second)

    assert diagnostics["dot"].item() == pytest.approx(-1.0)
    assert diagnostics["cosine"].item() == pytest.approx(-1 / (10 * 17) ** 0.5)
    assert diagnostics["negative_cosine"].item() == 1
    assert diagnostics["shared_cosine"].item() == pytest.approx(-1.0)
    assert diagnostics["shared_negative_cosine"].item() == 1
    assert diagnostics["shared_parameters"].item() == 1
    assert diagnostics["first_only_parameters"].item() == 1
    assert diagnostics["second_only_parameters"].item() == 1
    assert diagnostics["union_elements"].item() == 4
    assert diagnostics["shared_elements"].item() == 2


def test_gradient_agreement_statistics_handles_empty_streams() -> None:
    diagnostics = gradient_agreement_statistics([None], [None])

    assert diagnostics["cosine"].item() == 0
    assert diagnostics["negative_cosine"].item() == 0
    assert diagnostics["shared_cosine"].item() == 0
    assert diagnostics["union_elements"].item() == 0


def test_orthogonal_project_gradient_removes_global_direction_component() -> None:
    gradient = [torch.tensor([-1.0, 2.0]), torch.tensor([3.0])]
    direction = [torch.tensor([1.0, 0.0]), torch.tensor([1.0])]

    projected = orthogonal_project_gradient(gradient, direction)
    diagnostics = gradient_agreement_statistics(projected, direction)

    assert diagnostics["dot"].item() == pytest.approx(0.0, abs=1e-7)
    assert torch.equal(projected[0], torch.tensor([-2.0, 2.0]))
    assert torch.equal(projected[1], torch.tensor([2.0]))


def test_orthogonal_project_gradient_preserves_one_sided_and_zero_direction() -> None:
    gradient = [torch.tensor([1.0]), torch.tensor([2.0])]

    projected = orthogonal_project_gradient(
        gradient, [torch.zeros(1), None]
    )

    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(projected, gradient)
    )


def test_spectral_loss_matches_inverse_participation_rank_and_backpropagates() -> None:
    codes = torch.tensor(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
        requires_grad=True,
    )
    loss, diagnostics = spectral_effective_rank_loss(codes)

    assert loss.detach().item() == pytest.approx(0.5)
    assert diagnostics["effective_rank"].item() == pytest.approx(2.0)
    loss.backward()
    assert codes.grad is not None
    assert torch.isfinite(codes.grad).all()


def test_spectral_loss_penalizes_rank_one_codes() -> None:
    rank_one = torch.tensor([[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    rank_two = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])

    collapsed_loss, _ = spectral_effective_rank_loss(rank_one)
    spread_loss, _ = spectral_effective_rank_loss(rank_two)

    assert collapsed_loss.item() == pytest.approx(1.0)
    assert spread_loss < collapsed_loss


def test_identifier_means_are_equal_weight_and_differentiable() -> None:
    representations = torch.tensor(
        [[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]], requires_grad=True
    )
    identifiers = torch.tensor([7, 7, 9])

    means, unique = mean_representations_by_identifier(
        representations, identifiers
    )

    assert unique.tolist() == [7, 9]
    assert torch.allclose(means, torch.tensor([[2.0, 0.0], [0.0, 2.0]]))
    means.sum().backward()
    assert torch.allclose(
        representations.grad,
        torch.tensor([[0.5, 0.5], [0.5, 0.5], [1.0, 1.0]]),
    )


def test_task_prototype_bank_uses_current_graph_and_detached_history() -> None:
    bank = {3: torch.tensor([3.0, 0.0])}
    current = torch.tensor([[1.0, 0.0], [0.0, 2.0]], requires_grad=True)
    identifiers = torch.tensor([1, 3])

    joined, joined_ids = task_prototype_bank_representations(
        current, identifiers, bank, decay=0.5
    )

    assert joined_ids.tolist() == [1, 3]
    assert torch.equal(joined, current)
    assert torch.equal(bank[1], torch.tensor([1.0, 0.0]))
    assert torch.equal(bank[3], torch.tensor([1.5, 1.0]))
    joined.sum().backward()
    assert torch.equal(current.grad, torch.ones_like(current))


def test_task_prototype_bank_adds_absent_tasks_as_detached_anchors() -> None:
    bank = {1: torch.tensor([1.0, 0.0])}
    current = torch.tensor([[0.0, 2.0]], requires_grad=True)

    joined, joined_ids = task_prototype_bank_representations(
        current, torch.tensor([3]), bank, decay=0.9
    )

    assert joined_ids.tolist() == [1, 3]
    assert torch.equal(joined, torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
    joined.sum().backward()
    assert torch.equal(current.grad, torch.ones_like(current))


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


def test_vicreg_components_can_be_disabled_for_router_factorial() -> None:
    torch.manual_seed(19)
    first = torch.randn(8, 12, requires_grad=True)
    second = torch.randn(8, 12, requires_grad=True)

    loss, diagnostics = vicreg_support_loss(
        first,
        second,
        invariance_weight=0.0,
        variance_weight=0.0,
        covariance_weight=0.0,
    )

    assert loss == 0
    assert diagnostics["invariance_loss"] > 0
    assert diagnostics["variance_loss"] > 0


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


def test_sparse_memory_router_regularization_penalizes_collapsed_load() -> None:
    collapsed = torch.tensor(
        [
            [6.0, 5.0, 0.0, 0.0],
            [6.0, 5.0, 0.0, 0.0],
            [6.0, 5.0, 0.0, 0.0],
            [6.0, 5.0, 0.0, 0.0],
        ],
        requires_grad=True,
    )
    balanced = torch.tensor(
        [
            [6.0, 5.0, 0.0, 0.0],
            [0.0, 6.0, 5.0, 0.0],
            [0.0, 0.0, 6.0, 5.0],
            [5.0, 0.0, 0.0, 6.0],
        ]
    )

    collapsed_loss, collapsed_diagnostics = (
        sparse_memory_router_regularization(
            collapsed,
            collapsed,
            active_atoms=2,
            entropy_floor=0.6,
            entropy_weight=0.5,
            load_balance_weight=0.1,
        )
    )
    balanced_loss, balanced_diagnostics = (
        sparse_memory_router_regularization(
            balanced,
            balanced,
            active_atoms=2,
            entropy_floor=0.6,
            entropy_weight=0.5,
            load_balance_weight=0.1,
        )
    )

    assert collapsed_loss > balanced_loss
    assert (
        collapsed_diagnostics["load_effective_atoms"]
        < balanced_diagnostics["load_effective_atoms"]
    )
    assert (
        collapsed_diagnostics["load_top_fraction"]
        > balanced_diagnostics["load_top_fraction"]
    )
    collapsed_loss.backward()
    assert collapsed.grad is not None
    assert torch.isfinite(collapsed.grad).all()


def test_sparse_memory_router_regularization_enforces_entropy_domain() -> None:
    code = torch.zeros(2, 4)

    with pytest.raises(ValueError, match="log\\(active_atoms\\)"):
        sparse_memory_router_regularization(
            code,
            code,
            active_atoms=2,
            entropy_floor=1.0,
        )
