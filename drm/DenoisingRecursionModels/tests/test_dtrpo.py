from __future__ import annotations

import math

from models.drm_rl import (
    sample_dtrpo_pair_transition,
    trajectory_reduced_dpo_loss,
)
import pytest
import torch


def _pair() -> tuple[torch.Tensor, ...]:
    chosen_current = torch.zeros(2, 4, requires_grad=True)
    chosen_reference = torch.zeros(2, 4, requires_grad=True)
    rejected_current = torch.zeros(2, 4, requires_grad=True)
    rejected_reference = torch.zeros(2, 4, requires_grad=True)
    chosen_actions = torch.tensor(
        [[True, False, True, False], [False, True, False, False]]
    )
    rejected_actions = torch.tensor(
        [[False, True, False, False], [True, False, False, True]]
    )
    return (
        chosen_current,
        chosen_reference,
        rejected_current,
        rejected_reference,
        chosen_actions,
        rejected_actions,
    )


def test_dtrpo_equal_policy_and_reference_starts_at_log_two() -> None:
    tensors = _pair()

    loss, metrics = trajectory_reduced_dpo_loss(
        *tensors, beta=0.1, diffusion_steps=16
    )

    assert loss.item() == pytest.approx(math.log(2.0))
    assert torch.equal(metrics["dtrpo_margin"], torch.zeros(2))
    assert torch.equal(
        metrics["dtrpo_state_reduction_scale"], torch.full((2,), 16.0)
    )
    assert torch.equal(
        metrics["dtrpo_chosen_action_count"], torch.tensor([2, 1])
    )
    assert torch.equal(
        metrics["dtrpo_rejected_action_count"], torch.tensor([1, 2])
    )


def test_dtrpo_scores_only_new_actions_and_detaches_reference() -> None:
    tensors = list(_pair())
    with torch.no_grad():
        tensors[0][0, 0] = 0.5
        tensors[0][0, 1] = 100.0  # Inactive and therefore irrelevant.

    loss, metrics = trajectory_reduced_dpo_loss(
        *tensors, beta=0.25, diffusion_steps=16
    )
    loss.backward()

    assert metrics["dtrpo_chosen_score"][0].item() == pytest.approx(8.0)
    assert tensors[0].grad is not None
    assert tensors[0].grad[0, 0].abs().item() > 0
    assert tensors[0].grad[0, 1].item() == 0
    assert tensors[2].grad is not None
    assert tensors[1].grad is None
    assert tensors[3].grad is None


def test_dtrpo_requires_nonempty_matched_transition_actions() -> None:
    tensors = list(_pair())
    tensors[5][1] = False

    with pytest.raises(ValueError, match="at least one cell"):
        trajectory_reduced_dpo_loss(
            *tensors, beta=0.1, diffusion_steps=16
        )


@pytest.mark.parametrize("diffusion_steps", [0, -1, 1.5, True])
def test_dtrpo_requires_positive_integer_horizon(diffusion_steps: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        trajectory_reduced_dpo_loss(
            *_pair(), beta=0.1, diffusion_steps=diffusion_steps  # type: ignore[arg-type]
        )


def test_dtrpo_pair_sampler_shares_time_and_partitions_random_k_actions() -> None:
    eligible = torch.ones(64, 2, 32, dtype=torch.bool)
    eligible[:, 1, -4:] = False

    sample = sample_dtrpo_pair_transition(
        eligible,
        diffusion_steps=8,
        generator=torch.Generator().manual_seed(17),
    )

    assert sample.step_index.shape == (64,)
    assert sample.state_reduction_scale == 8
    assert sample.visible_before.shape == eligible.shape
    assert sample.newly_unmasked.shape == eligible.shape
    assert not (sample.visible_before & sample.newly_unmasked).any()
    assert not (sample.visible_before & ~eligible).any()
    assert not (sample.newly_unmasked & ~eligible).any()
    assert sample.newly_unmasked.any(dim=2).all()
    expected_before = torch.div(
        eligible.sum(dim=2) * sample.step_index[:, None],
        8,
        rounding_mode="floor",
    )
    assert torch.equal(sample.visible_before.sum(dim=2), expected_before)


def test_dtrpo_pair_sampler_is_reproducible_and_time_uniform() -> None:
    eligible = torch.ones(16_000, 2, 32, dtype=torch.bool)
    first = sample_dtrpo_pair_transition(
        eligible,
        diffusion_steps=8,
        generator=torch.Generator().manual_seed(23),
    )
    second = sample_dtrpo_pair_transition(
        eligible,
        diffusion_steps=8,
        generator=torch.Generator().manual_seed(23),
    )

    assert torch.equal(first.step_index, second.step_index)
    assert torch.equal(first.visible_before, second.visible_before)
    assert torch.equal(first.newly_unmasked, second.newly_unmasked)
    frequencies = torch.bincount(first.step_index, minlength=8) / 16_000
    assert (frequencies - 0.125).abs().max().item() < 0.01


def test_dtrpo_pair_sampler_rejects_conditioned_away_empty_steps() -> None:
    eligible = torch.ones(2, 2, 7, dtype=torch.bool)

    with pytest.raises(ValueError, match="at least one action per step"):
        sample_dtrpo_pair_transition(
            eligible,
            diffusion_steps=8,
            generator=torch.Generator().manual_seed(1),
        )
