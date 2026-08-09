import math

import pytest
import torch

from models.drm_rl import (
    apply_position_action,
    arc_verifier_reward,
    core_logits,
    group_relative_advantages,
    generalized_view_advantages,
    plackett_luce_log_prob,
    repeat_batch,
    sample_actions,
)


def test_core_logits_accepts_optional_diagnostics_output() -> None:
    logits = torch.randn(2, 3, 4)
    outputs = (object(), logits, object(), {"router_logits": torch.randn(2, 1)})
    assert core_logits(outputs) is logits


def test_repeat_batch_keeps_rollout_groups_contiguous() -> None:
    batch = {"x": torch.tensor([[1], [2]])}
    repeated = repeat_batch(batch, 3)
    assert repeated["x"].flatten().tolist() == [1, 1, 1, 2, 2, 2]


def test_plackett_luce_log_prob_matches_manual_prefix() -> None:
    scores = torch.log(torch.tensor([[1.0, 2.0, 3.0]]))
    order = torch.tensor([[2, 0, 1]])
    actual = plackett_luce_log_prob(scores, order, keep_count=2)
    expected_sum = math.log(3 / 6) + math.log(1 / 3)
    assert torch.allclose(actual, torch.tensor([expected_sum / 2]), atol=1e-6)


def test_sample_actions_never_emits_mask_and_remasks_unselected() -> None:
    generator = torch.Generator().manual_seed(7)
    logits = torch.zeros(2, 6, 5)
    actions = sample_actions(
        logits,
        keep_count=3,
        mask_token_id=4,
        token_temperature=0.9,
        position_temperature=0.5,
        generator=generator,
    )
    assert not (actions.tokens == 4).any()
    next_state = apply_position_action(
        actions.tokens,
        actions.position_order,
        keep_count=3,
        mask_token_id=4,
    )
    assert (next_state == 4).sum(dim=1).tolist() == [3, 3]


def test_arc_reward_ignores_easy_padding_accuracy() -> None:
    labels = torch.zeros(2, 900, dtype=torch.long)
    labels[:, 0:2] = torch.tensor([2, 3])
    predictions = labels.clone()
    predictions[1].zero_()

    reward, metrics = arc_verifier_reward(predictions, labels)
    assert metrics["exact"].tolist() == [1.0, 0.0]
    assert metrics["cell_accuracy"].tolist() == [1.0, 0.0]
    assert reward[0] > reward[1]


def test_group_relative_advantages_zero_constant_groups() -> None:
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
    advantages, active = group_relative_advantages(rewards, group_size=3)
    assert active.tolist() == [True, False]
    assert torch.allclose(advantages[:3].mean(), torch.tensor(0.0), atol=1e-6)
    assert advantages[3:].tolist() == [0.0, 0.0, 0.0]


def test_generalized_view_advantages_couple_matching_candidates() -> None:
    # Two views agree that candidate 0 generalizes and candidate 1 fails.
    rewards = torch.tensor([3.0, 0.0, 2.0, 0.0])
    advantages, active, metrics = generalized_view_advantages(
        rewards,
        prompt_count=1,
        augmentation_views=2,
        group_size=2,
    )
    shaped = advantages.reshape(1, 2, 2)
    assert (shaped[:, :, 0] > shaped[:, :, 1]).all()
    assert active.tolist() == [[True, True]]
    assert metrics["minimum_view_reward"].tolist() == [[2.0, 0.0]]


def test_generalized_view_advantages_reject_bad_layout() -> None:
    with pytest.raises(ValueError):
        generalized_view_advantages(
            torch.ones(3), prompt_count=1, augmentation_views=2, group_size=2
        )


def test_generalized_view_advantages_local_and_bundle_coefficients() -> None:
    rewards = torch.tensor([3.0, 0.0, 2.0, 0.0])

    # Local advantage only (generalization_coef = 0.0)
    adv_local, _, _ = generalized_view_advantages(
        rewards, prompt_count=1, augmentation_views=2, group_size=2,
        local_advantage_coef=1.0, generalization_coef=0.0
    )
    # Bundle advantage only (local_advantage_coef = 0.0)
    adv_bundle, _, _ = generalized_view_advantages(
        rewards, prompt_count=1, augmentation_views=2, group_size=2,
        local_advantage_coef=0.0, generalization_coef=1.0
    )
    # Combined advantage
    adv_combined, _, _ = generalized_view_advantages(
        rewards, prompt_count=1, augmentation_views=2, group_size=2,
        local_advantage_coef=1.0, generalization_coef=1.0
    )
    assert torch.allclose(adv_combined, adv_local + adv_bundle, atol=1e-5)
