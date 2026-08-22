from __future__ import annotations

import math

import pytest
import torch

from models.drm_rl import (
    apmpo_clipped_power_surrogate,
    apmpo_feedback_schedule,
    holder_clipped_surrogate,
)


def test_feedback_schedule_matches_paper_equations() -> None:
    rewards = torch.tensor([0.0, 0.0, 1.0, 1.0])
    p, upper, metrics = apmpo_feedback_schedule(
        rewards, gamma=0.8, delta=1e-6, clip_min=1e-4, clip_max=4e-4
    )
    fss = 0.5 / (0.5 + 1e-6)
    assert p == pytest.approx(math.exp(-0.4))
    assert upper == pytest.approx(1e-4 + 3e-4 * math.tanh(fss))
    assert float(metrics["apmpo_reward_mean"]) == 0.5
    assert float(metrics["apmpo_reward_std"]) == 0.5


def test_feedback_schedule_all_wrong_and_all_correct_endpoints() -> None:
    wrong_p, wrong_clip, _ = apmpo_feedback_schedule(
        torch.zeros(8), clip_min=1e-4, clip_max=4e-4
    )
    right_p, right_clip, _ = apmpo_feedback_schedule(
        torch.ones(8), clip_min=1e-4, clip_max=4e-4
    )
    assert wrong_p == 1.0
    assert wrong_clip == pytest.approx(1e-4)
    assert right_p == pytest.approx(math.exp(-0.8))
    assert right_clip == pytest.approx(4e-4)


def test_unclipped_apmpo_matches_holder_power_ratio_times_advantage() -> None:
    old = torch.zeros(2, 3)
    new = torch.tensor([[0.1, -0.2, 0.3], [-0.1, 0.4, 0.2]])
    advantages = torch.tensor([2.0, -3.0])
    apmpo, _ = apmpo_clipped_power_surrogate(
        new, old, advantages, p=0.8, clip_low=0.99, clip_high=10.0
    )
    holder, _, _, _ = holder_clipped_surrogate(
        new, old, advantages, p=0.8, clip_low=0.99, clip_high=10.0
    )
    torch.testing.assert_close(apmpo, holder)


def test_apmpo_clips_each_action_before_power_aggregation() -> None:
    old = torch.zeros(2, 2)
    new = torch.log(torch.tensor([[2.0, 0.5], [2.0, 0.5]])).requires_grad_()
    advantages = torch.tensor([1.0, -1.0])
    objective, metrics = apmpo_clipped_power_surrogate(
        new, old, advantages, p=1.0, clip_low=0.2, clip_high=0.1
    )
    # Positive credit uses min(r, clipped-r); negative credit uses the more
    # negative max(r, clipped-r) magnitude before restoring its sign.
    torch.testing.assert_close(objective, torch.tensor([0.8, -1.4]))
    assert float(metrics["apmpo_action_clipped_fraction"]) == 1.0
    (-objective.mean()).backward()
    assert new.grad is not None and bool(torch.isfinite(new.grad).all())


def test_apmpo_zero_advantage_is_exactly_inactive() -> None:
    objective, _ = apmpo_clipped_power_surrogate(
        torch.ones(1, 4),
        torch.zeros(1, 4),
        torch.zeros(1),
        p=0.8,
        clip_low=0.2,
        clip_high=0.4,
    )
    torch.testing.assert_close(objective, torch.zeros_like(objective))


@pytest.mark.parametrize("reward", [-0.1, 1.1, float("nan")])
def test_feedback_schedule_rejects_invalid_reward(reward: float) -> None:
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        apmpo_feedback_schedule(
            torch.tensor([reward]), clip_min=1e-4, clip_max=4e-4
        )


def test_apmpo_rejects_nonpositive_exponent() -> None:
    with pytest.raises(ValueError, match="positive"):
        apmpo_clipped_power_surrogate(
            torch.zeros(1, 2),
            torch.zeros(1, 2),
            torch.ones(1),
            p=0.0,
            clip_low=0.2,
            clip_high=0.4,
        )
