from __future__ import annotations

import math
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from models.losses import ACTLossHeadV2
from models.losses import IGNORE_LABEL_ID
from models.recursive_reasoning.rm import (
    ACTLoopState,
    RecurrentState,
    RecursiveReasoningConfig,
    RecursiveReasoningModel,
)
import pytest
import torch
from torch import nn
import train_drm_rl as train_drm_rl_module
from train_drm_rl import (
    BoundaryRecord,
    DOPSDTraceBatch,
    FixedStateBoundaryRecord,
    FixedStateBranchBatch,
    RolloutResult,
    _algorithm_name,
    _clean_learner_batch,
    _parameter_noisy_rollout_batch,
    _write_run_metadata,
    _clean_input_denoising_training_batch,
    _critic_passk_mc_update,
    _prepare_critic_passk_mc,
    _dga_backward,
    _dga_energy_update,
    _dtm_backward,
    _new_dtm_ema,
    _promote_dtm_phase,
    _dopsd_backward,
    _fixed_state_branch_backward,
    _grow_backward,
    _gepo_group_entropy_diagnostics,
    _group_exact_activity_metrics,
    _group_shaped_activity_metrics,
    _group_shaped_activity_metrics,
    _ensure_nonempty_completion_masks,
    _espo_update,
    _on_policy_elbo_self_distill_backward,
    _policy_backward,
    _half_window_boundary_indices,
    _random_boundary_indices,
    _stratified_boundary_indices,
    _supervised_backward,
    _restore_boundary_state,
    _sample_on_policy_elbo_forward_corruptions,
    _sample_vgrpo_group_shared_stratified_corruptions,
    _sample_vgrpo_group_shared_uniform_corruptions,
    _sampled_token_confidences,
    _sample_udm_forward_corruptions,
    _slim_grpo_backward,
    _slim_grpo_update,
    _spg_backward,
    _snapshot_boundary,
    _rspo_backward,
    _sdrl_backward,
    _trafl_backward,
    _terminal_energy_features,
    _topd_backward,
    _udm_grpo_backward,
    _gempo_backward,
    _gempo_population_group_size,
    _wd1_backward,
    _wd1_stepwise_backward,
    _validate_tree_configuration,
    _validate_holder_configuration,
    _validate_reinforce_action_score,
    _validate_exact_action_replay_metrics,
    _validate_reinforce_token_normalization,
    _validate_rollout_batch_arguments,
    _validate_psn_configuration,
    branch_rollout_state,
    collect_rollout_result,
    generate_rollouts,
    generate_suffix_rollouts_from_records,
    generate_tree_rollouts,
    select_self_reset_suffix_sources,
    tree_policy_backward,
)
from models.drm_rl import (
    PathStateCritic,
    TerminalEnergyHead,
    TrajectoryFlowNormalizer,
    fixed_state_action_log_probs,
    group_centered_rewards,
    latent_action_log_probs_from_log_probs,
    pass_at_k_grpo_advantages,
    binary_sign_advantages,
    sample_actions,
    tree_bottom_up_advantages,
    tree_descendant_means,
)


class _InputDenoisingBatchWrapper(nn.Module):
    def __init__(self, *, enabled: bool) -> None:
        super().__init__()
        self.model = SimpleNamespace(
            core=object(),
            config=SimpleNamespace(input_denoising=enabled),
        )


def test_parameter_noisy_rollout_controls_are_coherent_and_learner_is_clean() -> None:
    original = {
        "inputs": torch.zeros(3, 4, dtype=torch.long),
        "labels": torch.ones(3, 4, dtype=torch.long),
    }
    noisy = _parameter_noisy_rollout_batch(
        original,
        relative_std=0.001,
        scope="mlp",
        seed=41,
    )

    assert set(original) == {"inputs", "labels"}
    torch.testing.assert_close(
        noisy["coherent_recurrent_weight_noise_relative_std"],
        torch.full((3,), 0.001),
    )
    assert noisy["coherent_recurrent_weight_noise_seed"].tolist() == [41] * 3
    assert noisy["coherent_recurrent_weight_noise_scope"].tolist() == [1] * 3
    clean = _clean_learner_batch(noisy)
    assert set(clean) == set(original)
    assert clean["inputs"] is original["inputs"]


def _psn_args(**overrides) -> SimpleNamespace:
    values = dict(
        rollout_parameter_noise_relative_std=0.001,
        psn_importance_cap=10.0,
        token_objective="reinforce",
        policy_epochs=1,
        reinforce_token_normalization="boundary_mean",
        tree_objective="none",
        holder_p_start=None,
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        rl_zvp_exact_coef=0.0,
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        denoising_process_reward_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        lp_reg_coef=0.0,
        taco_coef=0.0,
        latent_loop_credit_coef=0.0,
        on_policy_elbo_coef=0.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_psn_configuration_allows_clean_control_and_noisy_treatment() -> None:
    _validate_psn_configuration(_psn_args())
    _validate_psn_configuration(
        _psn_args(rollout_parameter_noise_relative_std=0.0)
    )


@pytest.mark.parametrize(
    "overrides",
    (
        {"rollout_parameter_noise_relative_std": -0.1},
        {"psn_importance_cap": 1.0},
        {"policy_epochs": 2},
        {"token_exact_coef": 0.1},
        {"holder_p_start": 2.0},
    ),
)
def test_psn_configuration_rejects_unsafe_combinations(overrides) -> None:
    with pytest.raises(ValueError, match="PSN|parameter noise"):
        _validate_psn_configuration(_psn_args(**overrides))


def test_conjoint_rl_sft_uses_exact_clean_zero_auxiliary_controls() -> None:
    batch = {
        "inputs": torch.tensor([[2, 3, 0], [4, 5, 6]]),
        "labels": torch.tensor([[2, 3, 0], [4, 5, 6]]),
    }

    result = _clean_input_denoising_training_batch(
        _InputDenoisingBatchWrapper(enabled=True), batch
    )

    assert result is not batch
    assert set(batch) == {"inputs", "labels"}
    assert result["clean_inputs"] is batch["inputs"]
    assert not result["input_corruption_mask"].any()
    assert torch.equal(result["input_timesteps"], torch.zeros(2))
    assert torch.equal(result["input_denoising_aux_scale"], torch.zeros(2))
    assert torch.equal(
        result["input_denoising_effective_clean_probability"], torch.ones(2)
    )


def test_standard_rl_sft_batch_is_unchanged() -> None:
    batch = {"inputs": torch.tensor([[2, 3]]), "labels": torch.tensor([[2, 3]])}

    result = _clean_input_denoising_training_batch(
        _InputDenoisingBatchWrapper(enabled=False), batch
    )

    assert result is batch


def test_conjoint_rl_sft_smoke_ends_clean_without_adapter_gradients() -> None:
    config = RecursiveReasoningConfig(
        batch_size=1,
        seq_len=900,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=1,
        hidden_size=32,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=1,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=0,
        discrete_diffusion_init=True,
        diffusion_num_training_steps=10,
        diffusion_num_inference_steps=3,
        input_denoising=True,
        input_denoising_channels=8,
        input_denoising_blocks=1,
        input_denoising_feedback=False,
        input_denoising_aux_weight=0.03,
    )
    model = ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    batch = {
        "inputs": torch.randint(2, 12, (1, 900)),
        "labels": torch.randint(2, 12, (1, 900)),
        "puzzle_identifiers": torch.zeros(1, dtype=torch.long),
    }

    adapter_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "input_denoiser" in name
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    metrics = _supervised_backward(model, batch, coefficient=0.25)

    assert math.isfinite(metrics["sft_loss"])
    shared_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if "input_denoiser" not in name and parameter.grad is not None
    ]
    assert shared_gradients
    assert sum(float(gradient.abs().sum()) for gradient in shared_gradients) > 0
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if "input_denoiser" in name
    )
    optimizer.step()
    for name, parameter in model.named_parameters():
        if "input_denoiser" in name:
            torch.testing.assert_close(parameter, adapter_before[name], rtol=0, atol=0)


def test_group_exact_activity_distinguishes_dead_mixed_and_saturated_groups() -> None:
    metrics = _group_exact_activity_metrics(
        torch.tensor(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ]
        ),
        group_size=4,
    )
    assert metrics == pytest.approx(
        {
            "exact_all_wrong_group_fraction": 1 / 3,
            "exact_mixed_group_fraction": 1 / 3,
            "exact_all_correct_group_fraction": 1 / 3,
            "exact_active_group_fraction": 1 / 3,
            "exact_advantage_collapse_rate": 2 / 3,
        }
    )


def test_group_shaped_activity_reports_local_reward_collapse() -> None:
    metrics = _group_shaped_activity_metrics(
        torch.tensor(
            [
                0.5,
                0.5,
                0.5,
                0.5,
                0.1,
                0.2,
                0.3,
                0.4,
            ]
        ),
        group_size=4,
    )

    assert metrics["group_reward_std"] == pytest.approx(
        torch.tensor([0.0, 0.1118034]).mean().item()
    )
    assert metrics["shaped_advantage_collapse_rate"] == pytest.approx(0.5)
    assert metrics["shaped_active_group_fraction"] == pytest.approx(0.5)


def test_gepo_group_entropy_diagnostic_localizes_eligible_advantage_mass() -> None:
    token_log_prob = -torch.tensor(
        [
            [0.1, 0.1],
            [0.1, 0.1],
            [0.5, 0.5],
            [0.5, 0.5],
            [1.0, 1.0],
            [1.0, 1.0],
        ]
    )
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    exact = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    metrics = _gepo_group_entropy_diagnostics(
        token_log_prob,
        advantages,
        exact,
        group_size=2,
    )

    assert metrics["gepo_group_entropy_mean"] == pytest.approx(1.6 / 3.0)
    assert metrics["gepo_low_entropy_group_fraction"] == pytest.approx(1 / 3)
    assert metrics["gepo_high_entropy_group_fraction"] == pytest.approx(1 / 3)
    assert metrics["gepo_eligible_action_fraction"] == pytest.approx(1 / 3)
    assert metrics["gepo_eligible_advantage_abs_fraction"] == pytest.approx(1 / 3)
    assert metrics["gepo_exact_mixed_group_fraction"] == pytest.approx(2 / 3)
    assert metrics["gepo_exact_mixed_entropy_mean"] == pytest.approx(0.3)
    assert metrics["gepo_exact_mixed_entropy_std"] == pytest.approx(0.2)
    assert metrics[
        "gepo_exact_mixed_eligible_advantage_abs_fraction"
    ] == pytest.approx(0.25)


def test_gepo_group_entropy_diagnostic_constant_entropy_is_inactive() -> None:
    metrics = _gepo_group_entropy_diagnostics(
        torch.full((4, 3), -0.5),
        torch.tensor([1.0, -1.0, 1.0, -1.0]),
        torch.tensor([1.0, 0.0, 1.0, 0.0]),
        group_size=2,
    )

    assert metrics["gepo_group_entropy_std"] == 0.0
    assert metrics["gepo_eligible_action_fraction"] == 0.0
    assert metrics["gepo_eligible_advantage_abs_fraction"] == 0.0


def test_collect_rollout_blends_direct_pass_at_two_exact_credit(monkeypatch) -> None:
    labels = torch.full((4, 900), -100, dtype=torch.long)
    labels[:, 0] = 2
    predictions = torch.zeros(4, 900, dtype=torch.long)
    predictions[0, 0] = 2
    predictions[1:, 0] = 3
    rollout_batch = {
        "inputs": torch.zeros(4, 900, dtype=torch.long),
        "labels": labels,
    }
    empty_scores = torch.empty(4, 0)

    def fake_generate_rollouts(*_args, **_kwargs):
        return (
            rollout_batch,
            [],
            predictions,
            empty_scores,
            empty_scores,
            empty_scores,
            None,
            None,
            None,
        )

    monkeypatch.setattr(
        train_drm_rl_module,
        "generate_rollouts",
        fake_generate_rollouts,
    )
    _batch, result = collect_rollout_result(
        nn.Identity(),
        {"inputs": rollout_batch["inputs"][:1], "labels": labels[:1]},
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(1),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        pass_at_k=2,
        pass_at_k_exact_coef=1.0,
    )
    expected, active, _metrics = pass_at_k_grpo_advantages(
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
        group_size=4,
        target_k=2,
    )

    torch.testing.assert_close(result.advantages, expected)
    torch.testing.assert_close(result.active_groups, active)
    assert result.reward_metrics["pkpo_pass_at_k_estimate"].item() == pytest.approx(
        0.5
    )


def test_collect_rollout_uses_only_masked_region_reward_and_credit(monkeypatch) -> None:
    labels = torch.full((4, 900), -100, dtype=torch.long)
    labels[:, :3] = torch.tensor([2, 3, 1])
    predictions = labels.clone()
    predictions[1, 0] = 4
    predictions[3, 0] = 5
    # Errors outside the hidden region must not change MOSC reward.
    predictions[0, 1] = 9
    predictions[2, 1] = 9
    rollout_batch = {
        "inputs": torch.zeros(4, 900, dtype=torch.long),
        "labels": labels,
    }
    empty_scores = torch.empty(4, 0)
    seen = {}

    def fake_generate_rollouts(*_args, **kwargs):
        seen.update(kwargs)
        return (
            rollout_batch,
            [],
            predictions,
            empty_scores,
            empty_scores,
            empty_scores,
            None,
            None,
            None,
        )

    monkeypatch.setattr(train_drm_rl_module, "generate_rollouts", fake_generate_rollouts)
    hidden = torch.tensor(
        [[True] + [False] * 899] * 4,
        dtype=torch.bool,
    )
    hints = labels.clamp_min(0)
    hint_mask = torch.tensor(
        [[False, True, True] + [False] * 897] * 4,
        dtype=torch.bool,
    )
    _batch, result = collect_rollout_result(
        nn.Identity(),
        {"inputs": rollout_batch["inputs"][:1], "labels": labels[:1]},
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(1),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        fixed_output_hints=hints,
        fixed_output_hint_mask=hint_mask,
        reward_action_mask=hidden,
        masked_region_cell_reward_weight=0.5,
    )
    torch.testing.assert_close(result.rewards, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(
        result.reward_metrics["mosc_region_exact"],
        torch.tensor([1.0, 0.0, 1.0, 0.0]),
    )
    assert torch.equal(result.policy_action_mask, hidden)
    assert seen["fixed_output_hints"] is hints
    assert seen["fixed_output_hint_mask"] is hint_mask
    assert seen["fixed_output_hint_steps"].tolist() == [0, 0, 0, 0]


def test_collect_rollout_uses_binary_sign_on_all_fail_group(monkeypatch) -> None:
    labels = torch.full((4, 900), -100, dtype=torch.long)
    labels[:, 0] = 2
    predictions = torch.zeros(4, 900, dtype=torch.long)
    predictions[:, 0] = 3
    rollout_batch = {
        "inputs": torch.zeros(4, 900, dtype=torch.long),
        "labels": labels,
    }
    empty_scores = torch.empty(4, 0)

    def fake_generate_rollouts(*_args, **_kwargs):
        return (
            rollout_batch,
            [],
            predictions,
            empty_scores,
            empty_scores,
            empty_scores,
            None,
            None,
            None,
        )

    monkeypatch.setattr(
        train_drm_rl_module,
        "generate_rollouts",
        fake_generate_rollouts,
    )
    _batch, result = collect_rollout_result(
        nn.Identity(),
        {"inputs": rollout_batch["inputs"][:1], "labels": labels[:1]},
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(1),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        binary_sign_exact_coef=1.0,
    )

    torch.testing.assert_close(result.advantages, -torch.ones(4))
    assert result.active_groups.tolist() == [True]
    assert result.reward_metrics["sign_all_fail_group_fraction"].item() == 1.0


def test_collect_rollout_rl_zvp_uses_exact_grpo_only_for_mixed_groups(
    monkeypatch,
) -> None:
    labels = torch.full((4, 900), -100, dtype=torch.long)
    labels[:, 0] = 2
    predictions = torch.zeros(4, 900, dtype=torch.long)
    predictions[[0, 2], 0] = 2
    predictions[[1, 3], 0] = 3
    rollout_batch = {
        "inputs": torch.zeros(4, 900, dtype=torch.long),
        "labels": labels,
    }
    empty_scores = torch.empty(4, 0)

    monkeypatch.setattr(
        train_drm_rl_module,
        "generate_rollouts",
        lambda *_args, **_kwargs: (
            rollout_batch,
            [],
            predictions,
            empty_scores,
            empty_scores,
            empty_scores,
            None,
            None,
            None,
        ),
    )
    _batch, result = collect_rollout_result(
        nn.Identity(),
        {"inputs": rollout_batch["inputs"][:2], "labels": labels[:2]},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(1),
        prompt_count=2,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        rl_zvp_exact_coef=1.0,
    )

    torch.testing.assert_close(
        result.advantages,
        torch.tensor([1.0, -1.0, 1.0, -1.0]),
    )
    assert result.active_groups.tolist() == [True, True]
    assert result.reward_metrics["rl_zvp_exact_mixed_group"].tolist() == [1.0, 1.0]


def test_collect_rollout_uses_transform_pooled_credit_across_views(
    monkeypatch,
) -> None:
    labels = torch.full((4, 900), -100, dtype=torch.long)
    labels[:, 0] = 2
    predictions = torch.zeros(4, 900, dtype=torch.long)
    predictions[:2, 0] = 2
    predictions[2:, 0] = 3
    rollout_batch = {
        "inputs": torch.zeros(4, 900, dtype=torch.long),
        "labels": labels,
    }
    empty_scores = torch.empty(4, 0)

    monkeypatch.setattr(
        train_drm_rl_module,
        "generate_rollouts",
        lambda *_args, **_kwargs: (
            rollout_batch,
            [],
            predictions,
            empty_scores,
            empty_scores,
            empty_scores,
            None,
            None,
            None,
        ),
    )
    _batch, result = collect_rollout_result(
        nn.Identity(),
        {"inputs": rollout_batch["inputs"][:2], "labels": labels[:2]},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(1),
        prompt_count=1,
        augmentation_views=2,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=0.0,
        view_credit_mode="transform_pooled",
        view_pool_normalization="group_std",
    )

    torch.testing.assert_close(
        result.advantages, torch.tensor([1.0, 1.0, -1.0, -1.0])
    )
    assert result.active_groups.tolist() == [True]
    assert result.reward_metrics["ta_zero_gradient_view_fraction"].item() == 1.0


def test_collect_rollout_decouples_lightning_rewards_across_views(
    monkeypatch,
) -> None:
    labels = torch.full((4, 900), -100, dtype=torch.long)
    labels[:, :2] = torch.tensor([2, 3])
    predictions = torch.zeros(4, 900, dtype=torch.long)
    predictions[0, :2] = torch.tensor([2, 3])
    predictions[1, :2] = torch.tensor([2, 4])
    predictions[2, :2] = torch.tensor([4, 3])
    predictions[3, :2] = torch.tensor([12, 12])
    rollout_batch = {
        "inputs": torch.zeros(4, 900, dtype=torch.long),
        "labels": labels,
    }
    empty_scores = torch.empty(4, 0)

    monkeypatch.setattr(
        train_drm_rl_module,
        "generate_rollouts",
        lambda *_args, **_kwargs: (
            rollout_batch,
            [],
            predictions,
            empty_scores,
            empty_scores,
            empty_scores,
            None,
            None,
            None,
        ),
    )
    _batch, result = collect_rollout_result(
        nn.Identity(),
        {"inputs": rollout_batch["inputs"][:2], "labels": labels[:2]},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(1),
        prompt_count=1,
        augmentation_views=2,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        lightning_decoupled_rewards=True,
    )

    components = result.reward_metrics["lightning_reward_components"]
    assert components.shape == (4, 2)
    assert torch.equal(components[:, 0], result.reward_metrics["exact"])
    expected_components = []
    expected_activity = []
    for component in components.unbind(dim=1):
        advantage, active, _ = train_drm_rl_module.generalized_view_advantages(
            component,
            prompt_count=1,
            augmentation_views=2,
            group_size=2,
            minimum_weight=0.5,
            consistency_weight=0.25,
            generalization_coef=1.0,
            local_advantage_coef=1.0,
        )
        expected_components.append(advantage)
        expected_activity.append(active)
    composite = torch.stack(expected_components, dim=1).sum(dim=1)
    expected = (composite - composite.mean()) / composite.std(correction=0)

    torch.testing.assert_close(result.advantages, expected)
    torch.testing.assert_close(
        result.reward_metrics["lightning_component_advantages"],
        torch.stack(expected_components, dim=1),
    )
    assert torch.equal(
        result.active_groups,
        torch.stack(expected_activity, dim=0).any(dim=0),
    )


@pytest.mark.parametrize(
    ("exact", "group_size"),
    [
        (torch.zeros(4), 0),
        (torch.zeros(3), 2),
        (torch.zeros(2, 2), 2),
    ],
)
def test_group_exact_activity_rejects_invalid_layouts(
    exact: torch.Tensor,
    group_size: int,
) -> None:
    with pytest.raises(ValueError):
        _group_exact_activity_metrics(exact, group_size=group_size)


def test_boundary_snapshot_restores_drm_clocks_exactly() -> None:
    state = RecurrentState(
        decode_latent=torch.randn(2, 5, 3),
        scratchpad_latent=torch.randn(2, 5, 3),
        outer_timestep=torch.tensor([0.75, 0.25]),
        mask_fraction=torch.tensor([0.8, 0.3]),
    )
    original_outer = state.outer_timestep.clone()
    original_mask = state.mask_fraction.clone()
    record = _snapshot_boundary(
        step_index=2,
        timestep=250,
        state=state,
        tokens=torch.ones(2, 4, dtype=torch.long),
        position_order=torch.arange(4).expand(2, -1),
        keep_count=3,
    )

    state.outer_timestep.zero_()
    state.mask_fraction.fill_(1)
    restored = _restore_boundary_state(record, device="cpu")

    assert torch.equal(restored.outer_timestep, original_outer)
    assert torch.equal(restored.mask_fraction, original_mask)


def test_tree_configuration_is_fail_closed() -> None:
    args = SimpleNamespace(
        tree_objective="tmpo",
        tree_branching_factor=2,
        tree_branch_indices=[12, 15],
        group_size=4,
        policy_epochs=1,
        augmentation_views=1,
        token_objective="reinforce",
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        tmpo_beta=1.0,
        tree_path_log_prob_scale=1 / 900,
        tree_self_distill_lambda_max=0.0,
        tree_self_distill_gamma=2.0,
        tree_self_distill_tau_max=2.0,
        tree_self_distill_tau_beta=0.7,
    )
    _validate_tree_configuration(args, inference_steps=16)
    args.group_size = 8
    with pytest.raises(ValueError, match="tree group size"):
        _validate_tree_configuration(args, inference_steps=16)


def test_boundary_snapshot_rejects_missing_drm_clocks() -> None:
    state = RecurrentState(
        decode_latent=torch.randn(1, 5, 2),
        scratchpad_latent=torch.randn(1, 5, 2),
    )

    with pytest.raises(ValueError, match="outer_timestep and mask_fraction"):
        _snapshot_boundary(
            step_index=0,
            timestep=9,
            state=state,
            tokens=torch.ones(1, 4, dtype=torch.long),
            position_order=torch.arange(4).unsqueeze(0),
            keep_count=1,
        )


def test_branch_rollout_state_keeps_children_contiguous_and_independent() -> None:
    batch = {
        "inputs": torch.tensor([[10], [20]]),
        "labels": torch.tensor([[1], [2]]),
    }
    carry = ACTLoopState(
        recurrent_state=RecurrentState(
            decode_latent=torch.tensor([[[1.0]], [[2.0]]]),
            scratchpad_latent=torch.tensor([[[3.0]], [[4.0]]]),
            outer_timestep=torch.tensor([0.8, 0.4]),
            mask_fraction=torch.tensor([1.0, 0.5]),
        ),
        step_count=torch.tensor([2, 3], dtype=torch.int32),
        is_halted=torch.tensor([False, True]),
        active_batch=batch,
        task_prefix=torch.tensor([[[5.0]], [[6.0]]]),
    )
    grid = torch.tensor([[4, 4], [1, 4]])
    prefix = torch.tensor([[[7.0]], [[8.0]]])

    children, child_batch, child_grid, child_prefix = branch_rollout_state(
        carry,
        batch,
        grid,
        prefix,
        branching_factor=3,
    )
    assert child_batch["inputs"].flatten().tolist() == [10, 10, 10, 20, 20, 20]
    assert children.step_count.tolist() == [2, 2, 2, 3, 3, 3]
    assert child_grid.tolist() == [[4, 4], [4, 4], [4, 4], [1, 4], [1, 4], [1, 4]]
    assert child_prefix.flatten().tolist() == [7, 7, 7, 8, 8, 8]

    children.recurrent_state.decode_latent[0, 0, 0] = 99
    child_grid[0, 0] = 99
    assert children.recurrent_state.decode_latent[1, 0, 0] == 1
    assert carry.recurrent_state.decode_latent[0, 0, 0] == 1
    assert child_grid[1, 0] == 4
    assert grid[0, 0] == 4


class _ClockRecordingCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.puzzle_emb_len = 1
        self.masking_scheduler = SimpleNamespace(num_train_timesteps=10)

    def _embed_labels(
        self,
        tokens: torch.Tensor,
        task_prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        token_embeddings = tokens.to(torch.float32).unsqueeze(-1)
        if task_prefix is None:
            return token_embeddings
        return torch.cat((task_prefix, token_embeddings), dim=1)


class _ClockRecordingDRM(nn.Module):
    def __init__(self, *, seq_len: int = 4) -> None:
        super().__init__()
        self.core = _ClockRecordingCore()
        self.config = SimpleNamespace(mask_token_id=4, seq_len=seq_len)
        self.seen_outer_timestep: list[torch.Tensor] = []
        self.seen_mask_fraction: list[torch.Tensor] = []
        self.seen_grid: list[torch.Tensor] = []

    def initial_carry(
        self,
        batch: dict[str, torch.Tensor],
    ) -> ACTLoopState:
        batch_size = batch["inputs"].shape[0]
        task_prefix = torch.zeros(batch_size, 1, 1)
        masked = torch.full(
            (batch_size, self.config.seq_len),
            self.config.mask_token_id,
            dtype=torch.long,
        )
        decode_latent = self.core._embed_labels(masked, task_prefix)
        return ACTLoopState(
            recurrent_state=RecurrentState(
                decode_latent=decode_latent,
                scratchpad_latent=torch.zeros_like(decode_latent),
                outer_timestep=torch.ones(batch_size),
                mask_fraction=torch.ones(batch_size),
            ),
            step_count=torch.zeros(batch_size, dtype=torch.int32),
            is_halted=torch.zeros(batch_size, dtype=torch.bool),
            active_batch=batch,
            task_prefix=task_prefix,
        )

    def get_drm_inference_timesteps(self) -> list[int]:
        return [8, 3, 1]

    def get_drm_eval_puzzle_prefix(
        self,
        carry: ACTLoopState,
    ) -> torch.Tensor:
        return carry.recurrent_state.decode_latent[:, :1].clone()

    def forward(
        self,
        carry: ACTLoopState,
        batch: dict[str, torch.Tensor],
    ) -> tuple[ACTLoopState, dict[str, torch.Tensor]]:
        assert carry.recurrent_state.outer_timestep is not None
        assert carry.recurrent_state.mask_fraction is not None
        self.seen_outer_timestep.append(
            carry.recurrent_state.outer_timestep.clone()
        )
        self.seen_mask_fraction.append(
            carry.recurrent_state.mask_fraction.clone()
        )
        self.seen_grid.append(
            carry.recurrent_state.decode_latent[:, 1:, 0]
            .round()
            .to(torch.long)
            .clone()
        )
        logits = torch.zeros(
            batch["inputs"].shape[0],
            self.config.seq_len,
            self.config.mask_token_id + 1,
        )
        return carry, {"logits": logits}


def test_rollout_updates_and_records_clocks_from_remasked_grid() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    _, records, _, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(17),
        record_critic_features=True,
        record_critic_feature_pool_bank=True,
    )

    assert len(model.seen_outer_timestep) == 3
    torch.testing.assert_close(
        model.seen_outer_timestep[0],
        torch.ones(2),
    )
    torch.testing.assert_close(
        model.seen_outer_timestep[1],
        torch.full((2,), 8 / 9),
    )
    torch.testing.assert_close(
        model.seen_outer_timestep[2],
        torch.full((2,), 3 / 9),
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[0],
        torch.ones(2),
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[1],
        torch.full((2,), 0.75),
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[2],
        torch.full((2,), 0.25),
    )

    assert [record.step_index for record in records] == [1, 2]
    assert all(record.critic_features is not None for record in records)
    assert all(record.critic_feature_pool_bank is not None for record in records)
    assert all(
        set(record.critic_feature_pool_bank or ())
        == {"mean", "uncertainty", "unresolved", "instability", "confidence"}
        for record in records
    )
    for record in records:
        assert record.critic_feature_pool_bank is not None
        torch.testing.assert_close(
            record.critic_features,
            record.critic_feature_pool_bank["mean"],
        )
    assert torch.equal(
        records[0].outer_timestep,
        model.seen_outer_timestep[1],
    )
    assert torch.equal(
        records[0].mask_fraction,
        model.seen_mask_fraction[1],
    )
    assert torch.equal(
        records[1].outer_timestep,
        model.seen_outer_timestep[2],
    )
    assert torch.equal(
        records[1].mask_fraction,
        model.seen_mask_fraction[2],
    )


def test_fixed_output_hints_activate_at_declared_boundaries_and_persist() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.tensor([[0, 2, 3, 0]], dtype=torch.long),
    }
    hints = torch.tensor([[0, 2, 0, 0], [0, 0, 3, 0]], dtype=torch.long)
    hint_mask = torch.tensor(
        [[False, True, False, False], [False, False, True, False]]
    )

    _, _, predictions, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(20260811),
        fixed_output_hints=hints,
        fixed_output_hint_mask=hint_mask,
        fixed_output_hint_steps=torch.tensor([0, 1]),
    )

    assert model.seen_grid[0][0, 1].item() == 2
    assert model.seen_grid[0][1, 2].item() == model.config.mask_token_id
    assert model.seen_mask_fraction[0].tolist() == pytest.approx([0.75, 1.0])
    for step_grid in model.seen_grid[1:]:
        assert step_grid[0, 1].item() == 2
        assert step_grid[1, 2].item() == 3
    assert predictions[0, 1].item() == 2
    assert predictions[1, 2].item() == 3


@pytest.mark.parametrize(
    "kwargs,match",
    (
        (
            {"fixed_output_hints": torch.zeros(2, 4, dtype=torch.long)},
            "supplied together",
        ),
        (
            {
                "fixed_output_hints": torch.zeros(2, 4, dtype=torch.long),
                "fixed_output_hint_mask": torch.zeros(2, 4, dtype=torch.long),
                "fixed_output_hint_steps": torch.zeros(2, dtype=torch.long),
            },
            "boolean",
        ),
        (
            {
                "fixed_output_hints": torch.zeros(2, 4, dtype=torch.long),
                "fixed_output_hint_mask": torch.zeros(2, 4, dtype=torch.bool),
                "fixed_output_hint_steps": torch.tensor([0, 3]),
            },
            "outside the rollout",
        ),
    ),
)
def test_fixed_output_hints_fail_closed_on_invalid_contract(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        generate_rollouts(
            _ClockRecordingDRM(),
            {
                "inputs": torch.zeros(1, 4, dtype=torch.long),
                "labels": torch.zeros(1, 4, dtype=torch.long),
            },
            group_size=2,
            token_temperature=1.0,
            position_temperature=1.0,
            gradient_boundaries=1,
            generator=torch.Generator().manual_seed(1),
            **kwargs,
        )


def test_self_reset_source_selection_prefers_failed_base_and_keeps_random_control_matched() -> None:
    prompt_count = 2
    group_size = 4
    rows = prompt_count * group_size
    labels = torch.full((rows, 4), 2, dtype=torch.long)
    predictions = labels.clone()
    predictions[1] = 3
    records = []
    uniform = torch.full((rows, 4, 5), -torch.inf)
    uniform[..., :4] = math.log(0.25)
    for boundary in range(4):
        tokens = torch.full((rows, 4), boundary % 4, dtype=torch.long)
        records.append(
            _snapshot_boundary(
                step_index=boundary + 1,
                timestep=8 - boundary,
                state=RecurrentState(
                    decode_latent=torch.zeros(rows, 5, 1),
                    scratchpad_latent=torch.zeros(rows, 5, 1),
                    outer_timestep=torch.full((rows,), 0.8),
                    mask_fraction=torch.full((rows,), 0.5),
                ),
                tokens=tokens,
                position_order=torch.arange(4).expand(rows, -1),
                keep_count=boundary + 1,
                state_tokens=torch.full((rows, 4), 4, dtype=torch.long),
                proposal_log_probs=uniform,
            )
        )

    selected = select_self_reset_suffix_sources(
        records,
        predictions,
        labels,
        prompt_count=prompt_count,
        group_size=group_size,
        retained_base_rollouts=2,
        random_reset_generator=torch.Generator().manual_seed(91),
    )

    assert selected["source_rows"].tolist() == [1, 4]
    assert selected["source_offsets"].tolist() == [1, 0]
    assert selected["source_failed"].tolist() == [True, False]
    assert torch.all(
        (selected["self_record_indices"] > 0)
        & (selected["self_record_indices"] < len(records) - 1)
    )
    assert torch.all(
        (selected["random_record_indices"] > 0)
        & (selected["random_record_indices"] < len(records) - 1)
    )


def test_self_reset_suffix_resumes_cached_state_with_independent_branches() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    rollout_batch, records, _, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(20260810),
        record_stepwise_context=True,
    )

    predictions, action_steps = generate_suffix_rollouts_from_records(
        model,
        rollout_batch,
        records,
        source_rows=torch.tensor([0]),
        record_indices=torch.tensor([0]),
        branches=3,
        token_temperature=1.0,
        position_temperature=1.0,
        generator=torch.Generator().manual_seed(20260811),
    )

    assert predictions.shape == (1, 3, 4)
    assert action_steps.tolist() == [2]
    assert not predictions.eq(model.config.mask_token_id).any()
    # Three base calls at width two, then two resumed suffix calls at width
    # three. No prefix call is recomputed for each suffix branch.
    assert [clock.shape[0] for clock in model.seen_outer_timestep] == [2, 2, 2, 3, 3]


def test_tau_budget_rollout_is_monotonic_and_forces_clean_terminal_grid() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    _, _, predictions, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(18),
        rollout_remasking="tau_budget",
        tau_threshold=0.9,
        tau_budget_multiplier=1.0,
    )

    # Uniform logits never clear tau, so the forced fallback commits exactly
    # one new cell at each nonterminal boundary and never revokes it.
    torch.testing.assert_close(
        model.seen_mask_fraction[0], torch.ones(2)
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[1], torch.full((2,), 0.75)
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[2], torch.full((2,), 0.50)
    )
    assert not predictions.eq(model.config.mask_token_id).any()


def test_tau_budget_uses_probability_of_sampled_token_not_vocabulary_max() -> None:
    actions = SimpleNamespace(
        tokens=torch.tensor([[1, 0]]),
        token_log_probs_by_value=torch.log(
            torch.tensor([[[0.90, 0.10], [0.25, 0.75]]])
        ),
    )
    torch.testing.assert_close(
        _sampled_token_confidences(actions),
        torch.tensor([[0.10, 0.25]]),
    )


def test_tau_budget_rollout_released_code_floor_tracks_scheduled_progress() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    _, _, predictions, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(18),
        rollout_remasking="tau_budget",
        tau_threshold=0.9,
        tau_budget_multiplier=1.0,
        tau_progress_floor=True,
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[1], torch.full((2,), 0.75)
    )
    torch.testing.assert_close(
        model.seen_mask_fraction[2], torch.full((2,), 0.25)
    )
    assert not predictions.eq(model.config.mask_token_id).any()


def test_continuous_time_rollout_records_all_scalar_potentials_without_drift() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    baseline = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(20260716),
    )
    instrumented = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(20260716),
        record_continuous_time_potentials=True,
    )

    for index in (2, 3, 4, 5):
        torch.testing.assert_close(instrumented[index], baseline[index])
    assert baseline[7] is None
    potentials = instrumented[7]
    assert potentials is not None
    assert potentials.shape == (3, 2)
    assert torch.isfinite(potentials).all()


def test_fixed_raster_rollout_commits_deterministic_prefixes() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    result = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(20260115165),
        rollout_position_order="raster",
    )

    records = result[1]
    position_log_probs = result[4]
    assert records
    expected = torch.arange(4).expand(2, -1)
    for record in records:
        torch.testing.assert_close(record.position_order, expected)
    torch.testing.assert_close(position_log_probs, torch.zeros_like(position_log_probs))


def test_fixed_state_collection_is_row_local_and_does_not_change_rollouts() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    baseline = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(71),
    )
    instrumented_model = _ClockRecordingDRM()
    instrumented = generate_rollouts(
        instrumented_model,
        prompt_batch,
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(71),
        record_fixed_state_context=True,
        fixed_state_late_power=4.0,
        fixed_state_generator=torch.Generator().manual_seed(72),
    )
    torch.testing.assert_close(instrumented[2], baseline[2])
    torch.testing.assert_close(instrumented[3], baseline[3])
    boundary = instrumented[6]
    assert boundary is not None
    assert boundary.step_indices.shape == (4,)
    assert boundary.decode_latent.shape == (4, 5, 1)
    assert boundary.state_tokens.shape == (4, 4)
    assert boundary.proposal_log_probs.shape == (4, 4, 5)
    assert torch.all((0 <= boundary.step_indices) & (boundary.step_indices < 3))
    for row, step_index in enumerate(boundary.step_indices.tolist()):
        torch.testing.assert_close(
            boundary.outer_timestep[row],
            instrumented_model.seen_outer_timestep[step_index][row],
        )
        torch.testing.assert_close(
            boundary.mask_fraction[row],
            instrumented_model.seen_mask_fraction[step_index][row],
        )


def test_dopsd_collection_is_on_trajectory_compact_and_sampling_neutral() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    baseline = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(260704428),
    )
    instrumented = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(260704428),
        record_dopsd_context=True,
        dopsd_mask_threshold=0.5,
        dopsd_generator=torch.Generator().manual_seed(17),
    )

    for index in (2, 3, 4, 5):
        torch.testing.assert_close(instrumented[index], baseline[index])
    trace = instrumented[8]
    assert trace is not None
    assert trace.teacher_probabilities.shape == (4, 3, 4, 5)
    assert trace.teacher_probabilities.dtype == torch.float16
    assert trace.trajectory_masked.shape == (4, 3, 4)
    assert trace.trajectory_masked.dtype == torch.bool
    assert set(trace.student_step_indices.tolist()) <= {0, 1}
    selected_masks = trace.trajectory_masked.gather(
        1,
        trace.student_step_indices[:, None, None].expand(-1, 1, 4),
    ).squeeze(1)
    assert torch.equal(trace.state_tokens == 4, selected_masks)
    assert (selected_masks.float().mean(dim=1) > 0.5).all()


def test_topd_teacher_follows_student_grid_trace_without_sampling_drift() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    baseline = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=3,
        generator=torch.Generator().manual_seed(260716872),
    )
    teacher = _ClockRecordingDRM()
    instrumented = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=3,
        generator=torch.Generator().manual_seed(260716872),
        topd_teacher_model=teacher,
    )

    for index in (2, 3, 4, 5):
        torch.testing.assert_close(instrumented[index], baseline[index])
    records = instrumented[1]
    assert len(records) == 3
    for record in records:
        assert record.teacher_log_probabilities is not None
        assert record.teacher_log_probabilities.shape == (2, 4, 5)
        assert record.teacher_log_probabilities.dtype == torch.float16
        assert record.state_tokens is not None
    assert len(teacher.seen_mask_fraction) == 3
    torch.testing.assert_close(teacher.seen_mask_fraction[0], torch.ones(2))
    assert bool((teacher.seen_mask_fraction[1] < 1).all())


def test_topd_collects_one_trajectory_per_prompt_without_group_credit() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 900, dtype=torch.long),
        "labels": torch.zeros(1, 900, dtype=torch.long),
    }
    rollout_batch, result = collect_rollout_result(
        _ClockRecordingDRM(seq_len=900),
        prompt_batch,
        group_size=1,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=3,
        generator=torch.Generator().manual_seed(260716873),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.0,
        generalization_consistency_weight=0.0,
        generalization_advantage_coef=0.0,
        token_objective="topd",
        topd_teacher_model=_ClockRecordingDRM(seq_len=900),
    )

    assert rollout_batch["inputs"].shape[0] == 1
    assert len(result.records) == 3
    assert torch.equal(result.advantages, torch.zeros_like(result.advantages))
    assert torch.equal(result.active_groups, torch.tensor([False]))
    exact_metrics = _group_exact_activity_metrics(
        result.reward_metrics["exact"], group_size=1
    )
    shaped_metrics = _group_shaped_activity_metrics(
        result.rewards, group_size=1
    )
    assert exact_metrics["exact_mixed_group_fraction"] == pytest.approx(0.0)
    assert exact_metrics["exact_advantage_collapse_rate"] == pytest.approx(1.0)
    assert shaped_metrics["shaped_advantage_collapse_rate"] == pytest.approx(1.0)


def test_dopsd_collects_group_one_future_teacher_trace_without_group_credit() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 900, dtype=torch.long),
        "labels": torch.zeros(1, 900, dtype=torch.long),
    }
    rollout_batch, result = collect_rollout_result(
        _ClockRecordingDRM(seq_len=900),
        prompt_batch,
        group_size=1,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        generator=torch.Generator().manual_seed(260704428),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.0,
        generalization_consistency_weight=0.0,
        generalization_advantage_coef=0.0,
        token_objective="dopsd",
        dopsd_mask_threshold=0.5,
        dopsd_generator=torch.Generator().manual_seed(260704429),
    )

    assert rollout_batch["inputs"].shape[0] == 1
    assert torch.equal(result.advantages, torch.zeros_like(result.advantages))
    assert torch.equal(result.active_groups, torch.tensor([False]))
    assert result.dopsd_trace is not None
    assert result.dopsd_trace.student_step_indices.shape == (1,)
    assert result.dopsd_trace.teacher_probabilities.shape[:2] == (1, 3)
    assert result.dopsd_trace.trajectory_masked.shape[:2] == (1, 3)
    assert result.dopsd_trace.state_tokens.shape == (1, 900)


def test_tree_rollout_shares_prefix_compute_and_records_stochastic_edges() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    leaf_batch, records, predictions, path_log_probs = generate_tree_rollouts(
        model,
        prompt_batch,
        branch_indices=[1, 2],
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        generator=torch.Generator().manual_seed(20260809),
    )

    # The deterministic prefix and first branch boundary each run once for the
    # shared parent; only the second branch boundary sees its two parents.
    assert [clock.shape[0] for clock in model.seen_outer_timestep] == [1, 1, 2]
    assert leaf_batch["inputs"].shape[0] == 4
    assert predictions.shape == (4, 4)
    assert [record.tokens.shape[0] for record in records] == [2, 4]

    first, second = records
    assert first.behavior_latent_action_log_prob is not None
    assert second.behavior_latent_action_log_prob is not None
    expected_path = first.behavior_latent_action_log_prob.repeat_interleave(2)
    expected_path = expected_path + second.behavior_latent_action_log_prob
    torch.testing.assert_close(path_log_probs.cpu(), expected_path)

    # Each second-level sibling pair starts from exactly the same parent state,
    # while different parents are free to have diverged at the first branch.
    torch.testing.assert_close(second.decode_latent[0], second.decode_latent[1])
    torch.testing.assert_close(second.decode_latent[2], second.decode_latent[3])


class _EntropyVaryingDRM(_ClockRecordingDRM):
    def forward(
        self,
        carry: ACTLoopState,
        batch: dict[str, torch.Tensor],
    ) -> tuple[ACTLoopState, dict[str, torch.Tensor]]:
        call_index = len(self.seen_outer_timestep)
        new_carry, outputs = super().forward(carry, batch)
        # Step 1 is maximally uncertain; eligible step 2 is nearly deterministic.
        if call_index == 2:
            outputs["logits"][..., 0] = 12.0
        return new_carry, outputs


class _GridClockRecordingDRM(_ClockRecordingDRM):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(mask_token_id=4, seq_len=900)


class _TrainableTreeCore(_ClockRecordingCore):
    def __init__(self) -> None:
        super().__init__()
        self.logit_bias = nn.Parameter(torch.zeros(5))

    def encode_task(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.zeros(batch["inputs"].shape[0], 1, 1)

    def forward(
        self,
        state: RecurrentState,
        batch: dict[str, torch.Tensor],
        *,
        task_prefix: torch.Tensor,
        state_noise_scheduler,
    ) -> tuple[RecurrentState, torch.Tensor]:
        del task_prefix, state_noise_scheduler
        logits = self.logit_bias.view(1, 1, -1).expand(
            batch["inputs"].shape[0], 4, -1
        )
        return state, logits


class _TrainableTreeDRM(_ClockRecordingDRM):
    def __init__(self) -> None:
        super().__init__()
        self.core = _TrainableTreeCore()

    def forward(
        self,
        carry: ACTLoopState,
        batch: dict[str, torch.Tensor],
    ) -> tuple[ACTLoopState, dict[str, torch.Tensor]]:
        assert carry.recurrent_state.outer_timestep is not None
        assert carry.recurrent_state.mask_fraction is not None
        self.seen_outer_timestep.append(
            carry.recurrent_state.outer_timestep.clone()
        )
        self.seen_mask_fraction.append(
            carry.recurrent_state.mask_fraction.clone()
        )
        logits = self.core.logit_bias.view(1, 1, -1).expand(
            batch["inputs"].shape[0], self.config.seq_len, -1
        )
        return carry, {"logits": logits}


def test_terminal_tree_control_is_matched_but_not_bottom_up_credit() -> None:
    rewards = torch.tensor([2.0, 0.0, 0.0, 0.0])
    terminal_rows = tree_descendant_means(
        group_centered_rewards(rewards, group_size=4),
        branching_factor=2,
        depth=2,
    )
    _, bottom_up_metrics = tree_bottom_up_advantages(
        rewards,
        branching_factor=2,
        depth=2,
    )
    bottom_up_rows = [
        row.reshape(-1)
        for row in bottom_up_metrics["tree_node_advantages"]
    ]

    # Both methods assign the same descendant-averaged terminal signal to the
    # first branch. At the suffix branch, ordinary terminal credit retains the
    # prompt-tree baseline while causal credit subtracts the local sibling
    # baseline. This is the sole intended objective difference in the pilot.
    torch.testing.assert_close(terminal_rows[0], bottom_up_rows[0])
    assert not torch.equal(terminal_rows[1], bottom_up_rows[1])
    torch.testing.assert_close(
        terminal_rows[1], torch.tensor([1.5, -0.5, -0.5, -0.5])
    )
    torch.testing.assert_close(
        bottom_up_rows[1], torch.tensor([1.0, -1.0, 0.0, 0.0])
    )


@pytest.mark.parametrize("objective", ("terminal", "bottom_up"))
def test_tree_policy_backward_replays_variable_width_edges(objective: str) -> None:
    model = _TrainableTreeDRM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    leaf_batch, records, _, behavior_scores = generate_tree_rollouts(
        model,
        prompt_batch,
        branch_indices=[1, 2],
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        generator=torch.Generator().manual_seed(20260809),
    )
    metrics = tree_policy_backward(
        model,
        leaf_batch,
        records,
        torch.tensor([2.0, 0.0, 0.0, 0.0]),
        behavior_scores,
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        objective=objective,
    )
    gradient = model.core.logit_bias.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
    assert math.isfinite(metrics["tree_policy_loss"])
    assert metrics["tree_coefficient_abs"] > 0
    before = model.core.logit_bias.detach().clone()
    optimizer.step()
    assert not torch.equal(model.core.logit_bias.detach(), before)


def test_tmpo_tree_replay_updates_undercovered_reward_trajectory() -> None:
    model = _TrainableTreeDRM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    leaf_batch, records, _, behavior_scores = generate_tree_rollouts(
        model,
        prompt_batch,
        branch_indices=[1, 2],
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        generator=torch.Generator().manual_seed(37),
    )
    metrics = tree_policy_backward(
        model,
        leaf_batch,
        records,
        torch.tensor([0.0, 0.0, 0.0, 2.0]),
        behavior_scores,
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        objective="tmpo",
        tmpo_beta=1.0,
        path_log_prob_scale=0.01,
    )
    gradient = model.core.logit_bias.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
    assert metrics["tmpo_forward_kl"] > 0
    before = model.core.logit_bias.detach().clone()
    optimizer.step()
    assert not torch.equal(model.core.logit_bias.detach(), before)


def test_tree_replay_adds_late_positive_sibling_distillation() -> None:
    model = _TrainableTreeDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    leaf_batch, records, _, behavior_scores = generate_tree_rollouts(
        model,
        prompt_batch,
        branch_indices=[1, 2],
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        generator=torch.Generator().manual_seed(20261209675),
    )
    metrics = tree_policy_backward(
        model,
        leaf_batch,
        records,
        torch.tensor([2.0, 0.0, 0.0, 0.0]),
        behavior_scores,
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        objective="bottom_up",
        self_distill_lambda_max=3e-3,
        self_distill_gamma=2.0,
        self_distill_tau_max=2.0,
        self_distill_tau_beta=0.7,
        update_index=50,
        total_updates=100,
    )
    assert metrics["tree_self_distill_lambda"] > 0
    assert metrics["tree_self_distill_kl"] > 0
    assert metrics["tree_self_distill_active_cell_fraction"] > 0
    assert metrics["tree_self_distill_positive_child_fraction"] > 0
    assert model.core.logit_bias.grad is not None
    assert torch.isfinite(model.core.logit_bias.grad).all()


def test_tree_rollout_and_replay_smoke_on_real_recursive_reasoning_model() -> None:
    config = RecursiveReasoningConfig(
        batch_size=1,
        seq_len=16,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=1,
        hidden_size=32,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=1,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=0,
        discrete_diffusion_init=True,
        diffusion_num_training_steps=10,
        diffusion_num_inference_steps=3,
    )
    model = ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    prompt_batch = {
        "inputs": torch.randint(2, 12, (1, 16)),
        "labels": torch.randint(2, 12, (1, 16)),
        "puzzle_identifiers": torch.zeros(1, dtype=torch.long),
    }
    leaf_batch, records, predictions, behavior_scores = generate_tree_rollouts(
        model,
        prompt_batch,
        branch_indices=[1, 2],
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        generator=torch.Generator().manual_seed(71),
    )
    assert predictions.shape == (4, 16)
    assert [record.tokens.shape[0] for record in records] == [2, 4]

    metrics = tree_policy_backward(
        model,
        leaf_batch,
        records,
        torch.tensor([2.0, 0.0, 0.0, 0.0]),
        behavior_scores,
        branching_factor=2,
        token_temperature=1.0,
        position_temperature=1.0,
        objective="tmpo",
        path_log_prob_scale=1 / 16,
    )
    finite_gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert finite_gradients
    assert all(torch.isfinite(gradient).all() for gradient in finite_gradients)
    assert sum(float(gradient.abs().sum()) for gradient in finite_gradients) > 0
    updated_parameter = next(
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None and parameter.grad.abs().sum() > 0
    )
    before = updated_parameter.detach().clone()
    optimizer.step()
    after = updated_parameter.detach()
    assert not torch.equal(after, before)
    assert metrics["tmpo_forward_kl"] > 0


def test_entropy_topk_records_highest_uncertainty_boundary() -> None:
    model = _EntropyVaryingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    _, records, _, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        gradient_boundary_selection="entropy_topk",
        generator=torch.Generator().manual_seed(19),
    )

    assert [record.step_index for record in records] == [1]


def test_rldf_weighted_boundary_sampling_is_seeded_and_includes_initial() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    def selected(seed: int) -> list[int]:
        _, records, _, _, _, _, _, _, _ = generate_rollouts(
            _ClockRecordingDRM(),
            prompt_batch,
            group_size=2,
            token_temperature=1.0,
            position_temperature=1.0,
            gradient_boundaries=3,
            gradient_boundary_selection="rldf_weighted",
            boundary_generator=torch.Generator().manual_seed(seed),
            rldf_sampling_temperature=1.0,
            generator=torch.Generator().manual_seed(19),
            record_stepwise_context=True,
        )
        assert all(record.state_tokens is not None for record in records)
        return [record.step_index for record in records]

    # K equals the number of denoising actions, so exact weighted sampling
    # retains every boundary, including the high-noise initial action.
    assert selected(31) == selected(31) == [0, 1, 2]


def test_rldf_weighted_boundary_sampling_requires_generator() -> None:
    with pytest.raises(ValueError, match="dedicated generator"):
        generate_rollouts(
            _ClockRecordingDRM(),
            {
                "inputs": torch.zeros(1, 4, dtype=torch.long),
                "labels": torch.zeros(1, 4, dtype=torch.long),
            },
            group_size=2,
            token_temperature=1.0,
            position_temperature=1.0,
            gradient_boundaries=1,
            gradient_boundary_selection="rldf_weighted",
            generator=torch.Generator().manual_seed(19),
        )


def test_papo_entropy_weighted_prefers_high_entropy_with_sharp_alpha() -> None:
    _, records, _, _, _, _, _, _, _ = generate_rollouts(
        _EntropyVaryingDRM(),
        {
            "inputs": torch.zeros(1, 4, dtype=torch.long),
            "labels": torch.zeros(1, 4, dtype=torch.long),
        },
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        gradient_boundary_selection="papo_entropy_weighted",
        boundary_generator=torch.Generator().manual_seed(31),
        papo_entropy_alpha=100.0,
        generator=torch.Generator().manual_seed(19),
        record_stepwise_context=True,
    )

    assert [record.step_index for record in records] == [1]
    assert records[0].selection_entropy is not None


def test_papo_entropy_weighted_requires_generator() -> None:
    with pytest.raises(ValueError, match="dedicated generator"):
        generate_rollouts(
            _ClockRecordingDRM(),
            {
                "inputs": torch.zeros(1, 4, dtype=torch.long),
                "labels": torch.zeros(1, 4, dtype=torch.long),
            },
            group_size=2,
            token_temperature=1.0,
            position_temperature=1.0,
            gradient_boundaries=1,
            gradient_boundary_selection="papo_entropy_weighted",
            generator=torch.Generator().manual_seed(19),
        )


def test_rollout_records_gdsd_behavior_context_only_when_requested() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    _, ordinary_records, _, _, _, _, _, _, _ = generate_rollouts(
        model,
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(29),
    )
    _, gdsd_records, _, _, _, _, _, _, _ = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(29),
        record_gdsd_context=True,
    )
    _, stepwise_records, _, _, _, _, _, _, _ = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(29),
        record_stepwise_context=True,
    )
    _, holder_records, _, _, _, _, _, _, _ = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(29),
        record_holder_context=True,
    )
    _, delta_records, _, _, _, _, _, _, _ = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(29),
        record_delta_context=True,
    )

    assert all(record.state_tokens is None for record in ordinary_records)
    assert all(record.proposal_log_probs is None for record in ordinary_records)
    assert all(
        record.behavior_latent_action_log_prob is not None
        for record in ordinary_records
    )
    assert all(record.state_tokens is not None for record in gdsd_records)
    assert all(record.proposal_log_probs is not None for record in gdsd_records)
    assert all(record.state_tokens is not None for record in stepwise_records)
    assert all(
        record.proposal_log_probs is not None for record in stepwise_records
    )
    assert all(record.state_tokens is not None for record in holder_records)
    assert all(
        record.proposal_log_probs is not None for record in holder_records
    )
    assert all(record.delta_proxy_hidden is None for record in ordinary_records)
    assert [record.delta_proxy_hidden.shape for record in delta_records] == [
        (2, 3, 1),
        (2, 4, 1),
    ]
    assert [record.delta_chosen_probability.shape for record in delta_records] == [
        (2, 3),
        (2, 4),
    ]
    assert [record.delta_token_entropy.shape for record in delta_records] == [
        (2, 3),
        (2, 4),
    ]
    assert all(
        bool(torch.isfinite(record.delta_chosen_probability).all())
        for record in delta_records
    )
    for record in gdsd_records:
        assert record.state_tokens is not None
        assert record.proposal_log_probs is not None
        assert record.state_tokens.shape == (2, 4)
        assert record.proposal_log_probs.shape == (2, 4, 5)
        assert torch.isneginf(record.proposal_log_probs[..., 4]).all()
        expected, _, _ = latent_action_log_probs_from_log_probs(
            record.proposal_log_probs,
            tokens=record.tokens,
            position_order=record.position_order,
            keep_count=record.keep_count,
            position_temperature=1.0,
        )
        torch.testing.assert_close(
            record.behavior_latent_action_log_prob,
            expected,
        )


def test_stepwise_rollout_builds_boundary_specific_group_credit() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, 0] = 2
    rollout_batch, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(37),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        stepwise_advantage_coef=1.0,
    )

    assert rollout_batch["inputs"].shape == (2, 900)
    assert result.stepwise_advantages is not None
    assert result.stepwise_active_groups is not None
    assert result.stepwise_advantages.shape == (2, 2)
    assert result.stepwise_active_groups.shape == (2, 1)
    assert result.reward_metrics["stepwise_greedy_reward"].shape == (2, 2)
    assert result.reward_metrics["stepwise_aggregated_reward"].shape == (2, 2)
    assert result.reward_metrics["stepwise_turning_point"].shape == (2, 2)
    assert result.reward_metrics["stepwise_effective_reward"].shape == (2, 2)


def test_turning_point_rollout_builds_process_credit_and_diagnostics() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, 0] = 2
    _, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(41),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        stepwise_advantage_coef=1.0,
        stepwise_credit_mode="turning_point_one_shot",
        turning_point_include_initial_aligned=True,
    )

    assert result.stepwise_advantages is not None
    assert result.reward_metrics["stepwise_reward_delta"].shape == (2, 2)
    assert result.reward_metrics["stepwise_aggregated_reward"].shape == (2, 2)
    turning = result.reward_metrics["stepwise_turning_point"]
    assert turning.shape == (2, 2)
    assert set(turning.unique().tolist()).issubset({0.0, 1.0})
    assert result.reward_metrics["stepwise_latent_cosine_similarity"].shape == (
        2,
        2,
    )
    assert result.reward_metrics["stepwise_latent_cosine_delta"].shape == (2, 2)
    assert result.reward_metrics["stepwise_latent_reward_correlation"].ndim == 0


def test_papo_rollout_adds_sampled_one_step_process_reward() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, :2] = torch.tensor([2, 3])
    _, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        gradient_boundary_selection="papo_entropy_weighted",
        boundary_generator=torch.Generator().manual_seed(47),
        papo_entropy_alpha=1.0,
        generator=torch.Generator().manual_seed(43),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        stepwise_advantage_coef=0.5,
        stepwise_credit_mode="papo_one_shot",
    )

    process = result.reward_metrics["stepwise_sampled_reward"]
    torch.testing.assert_close(
        result.reward_metrics["stepwise_process_reward"],
        process,
    )
    expected = result.rewards.unsqueeze(0) + 0.5 * process
    torch.testing.assert_close(
        result.reward_metrics["stepwise_effective_reward"],
        expected,
    )
    assert "stepwise_greedy_reward" not in result.reward_metrics


def test_joint_stepwise_rollout_builds_time_group_normalized_credit() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, :2] = torch.tensor([2, 3])
    _, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(43),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        stepwise_advantage_coef=1.0,
        stepwise_credit_mode="joint_adjacent_one_shot",
    )

    assert result.stepwise_advantages is not None
    assert result.stepwise_advantages.shape == (2, 2)
    assert result.stepwise_active_groups is not None
    assert result.stepwise_active_groups.shape == (1, 1)
    assert result.reward_metrics["stepwise_joint_gain"].shape == (2, 2)
    assert result.reward_metrics["stepwise_joint_advantage"].shape == (2, 2)
    torch.testing.assert_close(
        result.stepwise_advantages,
        result.reward_metrics["stepwise_joint_advantage"],
    )


def test_collect_rollout_maps_full_step_continuous_time_credit_to_replay() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, :2] = torch.tensor([2, 3])
    rollout_batch, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        gradient_boundary_selection="random_uniform_all",
        boundary_generator=torch.Generator().manual_seed(260714522),
        generator=torch.Generator().manual_seed(41),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        continuous_time_rtg_coef=1.0,
    )

    assert rollout_batch["inputs"].shape == (2, 900)
    assert result.continuous_time_advantages is not None
    assert result.continuous_time_active_groups is not None
    assert result.continuous_time_advantages.shape == (len(result.records), 2)
    assert result.reward_metrics["continuous_time_full_step_potential"].shape == (
        3,
        2,
    )
    all_credit = result.reward_metrics["continuous_time_reward_to_go"]
    expected = all_credit.index_select(
        0, torch.tensor([record.step_index for record in result.records])
    )
    torch.testing.assert_close(result.continuous_time_advantages, expected)


def test_collect_rollout_builds_fixed_state_branch_groups() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, 0] = 2
    rollout_batch, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        generator=torch.Generator().manual_seed(73),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        fixed_state_step_coef=0.1,
        fixed_state_branches=2,
        fixed_state_late_power=4.0,
        fixed_state_generator=torch.Generator().manual_seed(74),
    )

    assert rollout_batch["inputs"].shape == (2, 900)
    fixed = result.fixed_state_branches
    assert fixed is not None
    assert fixed.completions.shape == (2, 2, 900)
    assert fixed.rewards.shape == (2, 2)
    assert fixed.advantages.shape == (2, 2)
    assert fixed.behavior_log_probs.shape == (2, 2)
    assert fixed.active_states.shape == (2,)
    assert fixed.action_counts.shape == (2,)
    assert (fixed.action_counts > 0).all()
    torch.testing.assert_close(fixed.advantages.sum(dim=1), torch.zeros(2))
    assert torch.isfinite(fixed.behavior_log_probs).all()
    assert result.reward_metrics["fixed_state_branch_reward"].shape == (2, 2)
    torch.testing.assert_close(
        result.reward_metrics["fixed_state_branch_advantage_abs"],
        fixed.advantages.abs(),
    )


def test_collect_rollout_builds_cached_suffix_dpr_credit() -> None:
    labels = torch.full((1, 900), -100, dtype=torch.long)
    labels[0, 0] = 2
    rollout_batch, result = collect_rollout_result(
        _GridClockRecordingDRM(),
        {"inputs": torch.zeros(1, 900, dtype=torch.long), "labels": labels},
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        gradient_boundary_selection="random_uniform_all",
        boundary_generator=torch.Generator().manual_seed(81),
        generator=torch.Generator().manual_seed(82),
        prompt_count=1,
        augmentation_views=1,
        generalization_minimum_weight=0.5,
        generalization_consistency_weight=0.25,
        generalization_advantage_coef=1.0,
        denoising_process_reward_coef=1.0,
        denoising_process_branches=2,
        denoising_process_boundary_generator=(
            torch.Generator().manual_seed(83)
        ),
        denoising_process_suffix_generator=torch.Generator().manual_seed(84),
    )

    assert rollout_batch["inputs"].shape == (2, 900)
    assert result.advantages.shape == (2,)
    assert result.reward_metrics["dpr_suffix_exact"].shape == (2, 2)
    assert result.reward_metrics["dpr_process_reward"].shape == (2,)
    assert result.reward_metrics["dpr_total_advantage"].shape == (2,)
    assert result.reward_metrics["dpr_selected_boundary_step"].shape == (2,)
    assert result.reward_metrics["dpr_suffix_action_steps"].shape == (2,)
    torch.testing.assert_close(
        result.advantages,
        result.reward_metrics["dpr_total_advantage"],
    )


class _ReplayCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.puzzle_emb_len = 1
        self.logits = nn.Parameter(torch.zeros(1, 4, 5))
        self.last_input_denoising_bypass = False
        self.last_training_mode = True

    def encode_task(self, batch: dict[str, torch.Tensor]) -> None:
        return None

    def forward(
        self,
        state: RecurrentState,
        batch: dict[str, torch.Tensor],
        *,
        task_prefix: None,
        state_noise_scheduler: None,
        bypass_training_only_input_denoising: bool = False,
    ) -> tuple[RecurrentState, torch.Tensor]:
        self.last_input_denoising_bypass = (
            bypass_training_only_input_denoising
        )
        self.last_training_mode = self.training
        return state, self.logits.expand(batch["inputs"].shape[0], -1, -1)


class _ReplayDRM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _ReplayCore()
        self.config = SimpleNamespace(mask_token_id=4, seq_len=4)


class _LatentLoopReplayCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.puzzle_emb_len = 1
        self.final_logits = nn.Parameter(torch.zeros(1, 4, 5))
        self.intermediate_logits = nn.Parameter(torch.zeros(1, 2, 4, 5))

    def encode_task(self, batch: dict[str, torch.Tensor]) -> None:
        return None

    def forward(
        self,
        state: RecurrentState,
        batch: dict[str, torch.Tensor],
        *,
        task_prefix: None,
        state_noise_scheduler: None,
        bypass_training_only_input_denoising: bool = False,
    ) -> tuple:
        batch_size = batch["inputs"].shape[0]
        zero = self.final_logits.new_zeros(batch_size)
        return (
            state,
            self.final_logits.expand(batch_size, -1, -1),
            (zero, zero),
            {
                "intermediate_logits": self.intermediate_logits.expand(
                    batch_size, -1, -1, -1
                )
            },
        )


class _LatentLoopReplayDRM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _LatentLoopReplayCore()
        self.config = SimpleNamespace(
            mask_token_id=4,
            seq_len=4,
            routed_intermediate_loss_weight=0.0,
        )


def test_fixed_state_branch_replay_is_on_policy_and_action_local() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.tensor(
            [
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
                [0, 0, 0, 0],
            ]
        ),
    }
    state_tokens = torch.tensor([[4, 1, 4, 0], [4, 4, 2, 1]])
    completions = torch.tensor(
        [
            [[0, 1, 2, 0], [3, 1, 1, 0]],
            [[1, 0, 2, 1], [2, 3, 2, 1]],
        ]
    )
    logits = model.core.logits.expand(2, -1, -1)
    behavior, counts = fixed_state_action_log_probs(
        logits,
        completions,
        state_tokens,
        mask_token_id=4,
        token_temperature=1.0,
    )
    boundary = FixedStateBoundaryRecord(
        step_indices=torch.tensor([1, 2]),
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.tensor([0.6, 0.2]),
        mask_fraction=torch.tensor([0.5, 0.5]),
        state_tokens=state_tokens,
        proposal_log_probs=torch.empty(0),
    )
    fixed = FixedStateBranchBatch(
        boundary=boundary,
        completions=completions,
        rewards=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        advantages=torch.tensor([[-0.5, 0.5], [0.5, -0.5]]),
        behavior_log_probs=behavior.detach(),
        active_states=torch.tensor([True, True]),
        action_counts=counts,
    )
    result = RolloutResult(
        records=[],
        predictions=torch.zeros(2, 4, dtype=torch.long),
        rewards=torch.zeros(2),
        advantages=torch.zeros(2),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([False]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
        fixed_state_branches=fixed,
    )

    metrics = _fixed_state_branch_backward(
        model,
        batch,
        result,
        coefficient=0.1,
        token_temperature=1.0,
    )

    assert metrics["fixed_state_ratio"] == pytest.approx(1.0)
    assert metrics["fixed_state_log_ratio_abs_max"] == pytest.approx(0.0)
    assert metrics["fixed_state_active_fraction"] == pytest.approx(1.0)
    assert metrics["fixed_state_action_count"] == pytest.approx(2.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()

    assert model.core.logits.grad.norm() > 0
    # Position 2 is committed in the second state but active in the first, so
    # the per-row expanded logits make a global zero-position assertion invalid.
    # The model-level test instead relies on the exact action-count invariant.


def test_dopsd_replay_uses_verified_rows_and_updates_student_only() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.tensor(
            [
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
            ]
        ),
    }
    trajectory_masked = torch.tensor(
        [
            [[True] * 4, [True] * 4, [False] * 4],
            [[True] * 4, [True] * 4, [False] * 4],
        ]
    )
    teacher_probabilities = torch.full((2, 3, 4, 5), 0.2)
    teacher_probabilities[:, 1, :, :] = 0.05
    teacher_probabilities[:, 1, :, 0] = 0.8
    trace = DOPSDTraceBatch(
        student_step_indices=torch.tensor([0, 0]),
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
        state_tokens=torch.full((2, 4), 4),
        teacher_probabilities=teacher_probabilities,
        trajectory_masked=trajectory_masked,
    )
    result = RolloutResult(
        records=[],
        predictions=torch.zeros(2, 4, dtype=torch.long),
        rewards=torch.zeros(2),
        advantages=torch.zeros(2),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([False]),
        reward_metrics={"exact": torch.tensor([1.0, 0.0])},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
        dopsd_trace=trace,
    )

    metrics = _dopsd_backward(
        model,
        batch,
        result,
        coefficient=1.0,
        beta=0.5,
    )

    assert metrics["dopsd_jsd"] > 0
    assert metrics["dopsd_verified_row_fraction"] == pytest.approx(0.5)
    assert metrics["dopsd_active_row_fraction"] == pytest.approx(0.5)
    assert metrics["dopsd_eligible_cell_fraction"] == pytest.approx(0.25)
    assert metrics["dopsd_teacher_steps_per_cell"] == pytest.approx(1.0)
    assert metrics["dopsd_student_step_mean"] == pytest.approx(0.0)
    assert metrics["dopsd_student_mask_fraction"] == pytest.approx(1.0)
    assert metrics["dopsd_verifier_exact"] == pytest.approx(1.0)
    assert metrics["dopsd_exact_rollout_fraction"] == pytest.approx(0.5)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0

    unverified_model = _ReplayDRM()
    unverified = _dopsd_backward(
        unverified_model,
        batch,
        result,
        coefficient=1.0,
        beta=0.5,
        verifier="none",
    )
    assert unverified["dopsd_verifier_exact"] == pytest.approx(0.0)
    assert unverified["dopsd_exact_rollout_fraction"] == pytest.approx(0.5)
    assert unverified["dopsd_verified_row_fraction"] == pytest.approx(1.0)
    assert unverified["dopsd_active_row_fraction"] == pytest.approx(1.0)
    assert unverified["dopsd_eligible_cell_fraction"] == pytest.approx(0.5)
    assert unverified_model.core.logits.grad is not None
    assert unverified_model.core.logits.grad.norm() > 0

    soft_model = _ReplayDRM()
    result.reward_metrics.update(
        dimensions=torch.tensor([1.0, 0.0]),
        cell_accuracy=torch.tensor([0.5, 1.0]),
        invalid_fraction=torch.tensor([0.0, 0.0]),
    )
    soft = _dopsd_backward(
        soft_model,
        batch,
        result,
        coefficient=1.0,
        beta=0.5,
        verifier="cell_validity",
    )
    assert soft["dopsd_verifier_exact"] == pytest.approx(0.0)
    assert soft["dopsd_verifier_cell_validity"] == pytest.approx(1.0)
    assert soft["dopsd_row_weight_mean"] == pytest.approx(0.625)
    assert soft["dopsd_verified_row_fraction"] == pytest.approx(1.0)
    assert soft_model.core.logits.grad is not None
    assert soft_model.core.logits.grad.norm() > 0


def test_topd_replay_uses_final_trace_actions_and_updates_student() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.tensor(
            [
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
            ]
        ),
    }
    teacher_logits = torch.zeros(2, 4, 5)
    teacher_logits[..., 0] = 2.0
    teacher_logits[..., 4] = -torch.inf
    teacher_log_probabilities = teacher_logits.log_softmax(dim=-1)
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    record = _snapshot_boundary(
        step_index=0,
        timestep=9,
        state=state,
        tokens=torch.zeros(2, 4, dtype=torch.long),
        position_order=torch.arange(4).expand(2, -1),
        keep_count=4,
        state_tokens=torch.full((2, 4), 4),
        teacher_log_probabilities=teacher_log_probabilities,
    )
    result = RolloutResult(
        records=[record],
        predictions=torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]]),
        rewards=torch.zeros(2),
        advantages=torch.zeros(2),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([False]),
        reward_metrics={"exact": torch.zeros(2)},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _topd_backward(
        model,
        batch,
        result,
        coefficient=1.0,
        token_temperature=1.0,
    )

    assert metrics["topd_boundary_count"] == pytest.approx(1.0)
    assert metrics["topd_trace_retained_fraction"] == pytest.approx(0.5)
    assert metrics["topd_trace_active_row_fraction"] == pytest.approx(1.0)
    assert metrics["topd_teacher_preferred_fraction"] == pytest.approx(1.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad[..., 0].sum() < 0
    assert model.core.last_input_denoising_bypass is True

    exact_model = _ReplayDRM()
    exact_metrics = _topd_backward(
        exact_model,
        batch,
        result,
        coefficient=1.0,
        token_temperature=1.0,
        divergence_mode="full_vocab",
    )
    assert exact_metrics["topd_reverse_kl_exact"] > 0
    assert exact_metrics["topd_retained_actions"] == pytest.approx(2.0)
    assert exact_model.core.logits.grad is not None
    assert torch.isfinite(exact_model.core.logits.grad).all()
    assert exact_model.core.logits.grad.norm() > 0
    assert exact_model.core.last_input_denoising_bypass is True


def test_sdrl_accumulates_reward_and_distillation_gradients() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.tensor(
            [
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
                [0, 0, IGNORE_LABEL_ID, IGNORE_LABEL_ID],
            ]
        ),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(43),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=2,
    )
    teacher = torch.full((2, 3, 4, 5), 0.2)
    teacher[:, 1, :, :] = 0.05
    teacher[:, 1, :, 0] = 0.8
    trace = DOPSDTraceBatch(
        student_step_indices=torch.tensor([0, 0]),
        decode_latent=state.decode_latent,
        scratchpad_latent=state.scratchpad_latent,
        outer_timestep=state.outer_timestep,
        mask_fraction=state.mask_fraction,
        state_tokens=torch.full((2, 4), 4),
        teacher_probabilities=teacher,
        trajectory_masked=torch.tensor(
            [
                [[True] * 4, [True] * 4, [False] * 4],
                [[True] * 4, [True] * 4, [False] * 4],
            ]
        ),
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([0.5, -0.5]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={"exact": torch.tensor([1.0, 0.0])},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
        dopsd_trace=trace,
    )

    metrics = _sdrl_backward(
        model,
        batch,
        result,
        dopsd_coefficient=1.0,
        dopsd_beta=0.5,
        token_temperature=1.0,
        group_size=2,
    )

    assert math.isfinite(metrics["policy_loss"])
    assert metrics["dopsd_jsd"] > 0
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_dopsd_launcher_is_evidence_gated_and_isolates_trace_distillation() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_dopsd_rl.sh"
    ).read_text(encoding="utf-8")

    assert "repo_w2048_dopsd_20260809" in launcher
    assert "DENOISING_PROGRESS_RL_COMPLETE" in launcher
    assert "GDSD_TLC_RL_COMPLETE" in launcher
    assert "FINAL_QUEUE_RUN/SDRL_COMPLETE" in launcher
    assert "scripts/select_dopsd_gate.py" in launcher
    assert "DOPSD_RL_SKIPPED" in launcher
    assert "DOPSD_RL_COMPLETE" in launcher
    assert "--token-objective dopsd" in launcher
    assert "--dopsd-coef 1.0" in launcher
    assert "--dopsd-mask-threshold 0.5" in launcher
    assert "--dopsd-jsd-beta 0.5" in launcher
    assert "--position-coef 0.0 --entropy-coef 0.0" in launcher
    assert "--gradient-boundaries 1" in launcher
    assert "MILESTONES=(25 50 75 100 125 150 175 200)" in launcher
    assert "random AIRV32; pass@2, pass@1, pass@5, pass@10, cell" in launcher


def test_topd_launcher_is_trace_faithful_and_query_label_free() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_topd_transfer.sh"
    ).read_text(encoding="utf-8")

    assert "INFERENCE_BATCH_SCREEN_COMPLETE" in launcher
    assert "teacher_selection=causal pre-conjoint-50k source-lineage TTT control" in launcher
    assert "teacher_state=forced along exact student partial grids" in launcher
    assert "query_labels_used_for_training=false" in launcher
    assert "--token-objective topd" in launcher
    assert "--topd-coef 1" in launcher
    assert "--topd-divergence-mode full_vocab" in launcher
    assert "--token-temperature 1.0" in launcher
    assert "--prompt-batch-size 16 --group-size 1" in launcher
    assert "--augmentation-views 1" in launcher
    assert "--gradient-boundaries 16 --gradient-boundary-selection uniform" in launcher
    assert "--position-coef 0 --entropy-coef 0" in launcher
    assert "--sft-coef 0" in launcher
    assert "MILESTONES=(25 75 125)" in launcher
    assert "LR_LABELS=(paper_2e7 transfer_1e6)" in launcher
    assert "[paper_2e7]=2e-7" in launcher
    assert "[transfer_1e6]=1e-6" in launcher
    assert "CUDA_SMOKE_COMPLETE" in launcher
    assert "PREFLIGHT_FILES=(" in launcher
    assert 'PREFLIGHT_HASH="$(sha256sum' in launcher
    assert 'preflight_source_sha256=$PREFLIGHT_HASH' in launcher
    assert 'grep -qx "$PREFLIGHT_HASH"' in launcher
    assert "--steps 1 --prompt-batch-size 16 --group-size 1" in launcher
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in launcher
    assert "evaluate_checkpoint_at frozen_teacher_reference 6250" in launcher
    assert "evaluate_checkpoint_at no_rl_control 6250" in launcher
    assert "evaluate_checkpoint_at annealed_practical_reference 6250" in launcher
    assert 'evaluate_checkpoint_at "topd_$label"' in launcher
    assert 'local label="$1" step="$2" checkpoint="$3" config="$4"' in launcher
    assert "evaluators.0.pass_Ks=[1,2,5,10,32]" in launcher
    assert "scripts/compare_arc_candidate_ranks.py" in launcher
    assert "--paired-samples 20000" in launcher
    assert "TOPD_TRANSFER_COMPLETE" in launcher
    assert "activity_audit_step_$step.json" in launcher
    assert "scripts/audit_rl_training_activity.py" in launcher
    assert "--objective topd" in launcher
    assert "--frozen-key-fragment input_denoiser" in launcher


def test_current_dopsd_is_matched_to_topd_and_reuses_control() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_current_dopsd.sh"
    ).read_text(encoding="utf-8")

    assert "TOPD_TRANSFER_COMPLETE" in launcher
    assert "input_denoising_lite_no_aux/step_6250" in launcher
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in launcher
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in launcher
    assert "--token-objective dopsd" in launcher
    assert 'DIVERGENCE_LABELS=(paper_forward_kl symmetric_jsd)' in launcher
    assert '[paper_forward_kl]=0' in launcher
    assert '[symmetric_jsd]=0.5' in launcher
    assert '--dopsd-coef 1 --dopsd-mask-threshold 0.5 --dopsd-jsd-beta "$beta"' in launcher
    assert "--prompt-batch-size 16 --group-size 1" in launcher
    assert "--augmentation-views 1" in launcher
    assert "--optimizer adamw --learning-rate 1e-6 --sft-coef 0" in launcher
    assert "MILESTONES=(25 75 125)" in launcher
    assert "TOPD_RUN/evals/no_rl_control/airv32/step_6250/metrics.json" in launcher
    assert 'evals/dopsd_$label/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json' in launcher
    assert 'no_rl_vs_dopsd_${label}_step${step}.json' in launcher
    assert "evals/dopsd/airv32" not in launcher
    assert "evaluators.0.pass_Ks=[1,2,5,10,32]" in launcher
    assert "scripts/compare_arc_candidate_ranks.py" in launcher
    assert "--paired-samples 20000" in launcher
    assert "DOPSD_CURRENT_COMPLETE" in launcher
    assert "activity_audit_step_$step.json" in launcher
    assert "scripts/audit_rl_training_activity.py" in launcher
    assert "--objective dopsd" in launcher
    assert "--frozen-key-fragment input_denoiser" in launcher


def test_slim_launcher_is_cached_behavior_and_decoder_matched() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_slim_rl.sh"
    ).read_text(encoding="utf-8")

    assert "DOPSD_RL_COMPLETE" in launcher and "DOPSD_RL_SKIPPED" in launcher
    assert "ARMS=(scheduled tau_strict tau_floor)" in launcher
    assert "causal_difference=rollout remasking only" in launcher
    assert "optimizer_updates_per_arm=$EXPECTED_UPDATES_PER_ARM" in launcher
    assert "--steps \"$RL_STEPS\"" in launcher
    assert "--group-size \"$GROUP_SIZE\"" in launcher
    assert "--augmentation-views 1" in launcher
    assert "--token-objective slim_grpo" in launcher
    assert "--slim-quadrature-nodes \"$QUADRATURE_NODES\"" in launcher
    assert "--slim-minibatch-size \"$MINIBATCH_SIZE\"" in launcher
    assert "--slim-kl-coef 0.01" in launcher
    assert "--optimizer adamw --learning-rate \"$RL_LR\" --sft-coef 0" in launcher
    assert "--gspo-clip-low 0.1 --gspo-clip-high 0.1" in launcher
    assert "slim_released_minibatch_fidelity" in launcher
    assert "MILESTONES=(25 50)" in launcher
    assert "random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell" in launcher


def test_sdrl_launcher_is_joint_and_has_matched_component_arms() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_sdrl.sh"
    ).read_text(encoding="utf-8")

    assert "repo_w2048_sdrl_20260809" in launcher
    assert "drm_w2048_step1600k_ttt5k_grow_rl_20260809" in launcher
    assert "GROW_RL_COMPLETE" in launcher
    assert "ARMS=(reward_only32 distill_only32 joint_sdrl32)" in launcher
    assert "--rollout-inference-steps 32" in launcher
    assert "objective=dopsd" in launcher
    assert "objective=sdrl" in launcher
    assert "MILESTONES=(25 50 100)" in launcher
    assert "for nfe in 8 16 32" in launcher
    assert "scripts/audit_sdrl_protocol.py" in launcher
    assert "SDRL_COMPLETE" in launcher


class _TraFLReplayCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.puzzle_emb_len = 1
        self.logits = nn.Parameter(torch.zeros(1, 4, 5))
        self.register_buffer("scratchpad_init", torch.zeros(1, 5, 2))
        self.masking_scheduler = SimpleNamespace(
            num_train_timesteps=10,
            get_mask_ratios=lambda timesteps: timesteps / 10,
        )

    def encode_task(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        mean = batch["inputs"].to(torch.float32).mean(dim=1)
        return torch.stack((mean, 1.0 - mean), dim=1).unsqueeze(1)

    def _embed_labels(
        self,
        tokens: torch.Tensor,
        task_prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        embedded = tokens.to(torch.float32).unsqueeze(-1).expand(-1, -1, 2)
        return embedded if task_prefix is None else torch.cat((task_prefix, embedded), dim=1)

    def forward(
        self,
        state: RecurrentState,
        batch: dict[str, torch.Tensor],
        *,
        task_prefix: torch.Tensor | None,
        state_noise_scheduler: None,
    ) -> tuple[RecurrentState, torch.Tensor]:
        return state, self.logits.expand(batch["inputs"].shape[0], -1, -1)


class _TraFLReplayDRM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _TraFLReplayCore()
        self.config = SimpleNamespace(mask_token_id=4, seq_len=4)


class _WD1ReplayCore(nn.Module):
    def __init__(self, seq_len: int = 900) -> None:
        super().__init__()
        self.puzzle_emb_len = 1
        self.logits = nn.Parameter(torch.zeros(1, seq_len, 5))
        self.register_buffer("scratchpad_init", torch.zeros(1, seq_len + 1, 2))
        self.masking_scheduler = SimpleNamespace(
            num_train_timesteps=10,
            get_mask_ratios=lambda timesteps: timesteps / 10,
        )

    def encode_task(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.zeros(batch["inputs"].shape[0], 1, 2)

    def _embed_labels(
        self,
        tokens: torch.Tensor,
        task_prefix: torch.Tensor | None,
    ) -> torch.Tensor:
        embedded = tokens.to(torch.float32).unsqueeze(-1).expand(-1, -1, 2)
        return embedded if task_prefix is None else torch.cat((task_prefix, embedded), dim=1)

    def forward(
        self,
        state: RecurrentState,
        batch: dict[str, torch.Tensor],
        *,
        task_prefix: torch.Tensor | None,
        state_noise_scheduler: None,
    ) -> tuple[RecurrentState, torch.Tensor]:
        return state, self.logits.expand(batch["inputs"].shape[0], -1, -1)


class _WD1ReplayDRM(nn.Module):
    def __init__(self, seq_len: int = 900) -> None:
        super().__init__()
        self.core = _WD1ReplayCore(seq_len)
        self.config = SimpleNamespace(mask_token_id=4, seq_len=seq_len)


def test_terminal_energy_features_are_label_free_and_completion_conditioned() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.tensor([[2, 2, 2, 2], [3, 3, 3, 3]]),
    }
    candidates = torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]])
    first = _terminal_energy_features(model, batch, candidates)
    batch["labels"] = torch.full_like(batch["labels"], 4)
    second = _terminal_energy_features(model, batch, candidates)

    assert first.shape == (2, 11)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first[0], first[1])


def test_dga_energy_update_learns_ranking_and_returns_detached_weights() -> None:
    head = TerminalEnergyHead(input_dim=5, hidden_dim=8)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0)
    features = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]
    )
    weights, metrics = _dga_energy_update(
        head,
        optimizer,
        features,
        torch.tensor([1.0, 0.0]),
        group_size=2,
        epochs=2,
        beta=1.0,
        minimum_reward_gap=1e-6,
        temperature=0.5,
        clip_factor=2.0,
        max_grad_norm=1.0,
    )

    torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
    assert not weights.requires_grad
    assert weights[0] > weights[1]
    assert metrics["dga/energy_pair_count"] == 1
    assert metrics["dga/energy_grad_norm"] > 0


def test_dga_weighted_diffusion_backward_uses_frozen_reference() -> None:
    model = _TraFLReplayDRM()
    reference = _TraFLReplayDRM()
    reference.load_state_dict(model.state_dict())
    reference.requires_grad_(False)
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _dga_backward(
        model,
        reference,
        batch,
        result,
        torch.tensor([0.75, 0.25]),
        group_size=2,
        mask_samples=3,
        kl_coefficient=0.1,
        generator=torch.Generator().manual_seed(117),
    )

    assert metrics["dga_active_fraction"] > 0
    assert metrics["dga_weighted_masked_kl"] == pytest.approx(0.0, abs=1e-6)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_grow_backward_uses_signed_credit_and_frozen_reference() -> None:
    model = _TraFLReplayDRM()
    reference = _TraFLReplayDRM()
    reference.load_state_dict(model.state_dict())
    reference.requires_grad_(False)
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _grow_backward(
        model,
        reference,
        batch,
        result,
        mask_samples=3,
        reference_kl_coefficient=0.025,
        generator=torch.Generator().manual_seed(117),
    )

    assert metrics["grow_active_fraction"] > 0
    assert metrics["grow_reference_kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["grow_advantage_abs_mean"] > 0
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_dtm_backward_uses_fixed_reference_and_forward_masked_states() -> None:
    model = _TraFLReplayDRM()
    reference = _TraFLReplayDRM()
    reference.load_state_dict(model.state_dict())
    reference.requires_grad_(False)
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _dtm_backward(
        model,
        reference,
        batch,
        result,
        group_size=2,
        mask_samples=3,
        tilt_increment=0.5,
        max_log_weight=5.0,
        generator=torch.Generator().manual_seed(731),
    )

    assert metrics["dtm_active_fraction"] > 0
    assert metrics["dtm_forward_kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["dtm_reverse_kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["dtm_weight_std"] > 0
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_dtm_phase_promotes_ema_into_student_and_fixed_teacher() -> None:
    student = nn.Linear(2, 1, bias=False)
    teacher = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        student.weight.fill_(1.0)
        teacher.weight.copy_(student.weight)
    teacher.requires_grad_(False)
    ema = _new_dtm_ema(student, decay=0.5)

    with torch.no_grad():
        student.weight.fill_(2.0)
    ema.update(student)
    next_ema = _promote_dtm_phase(
        student,
        teacher,
        ema,
        decay=0.5,
    )

    torch.testing.assert_close(student.weight, torch.full_like(student.weight, 1.5))
    torch.testing.assert_close(teacher.weight, student.weight)
    torch.testing.assert_close(next_ema.shadow["weight"], student.weight)
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())


def test_dtm_frozen_source_cli_and_launcher_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_drm_rl.py",
            "--source-config",
            "source.yaml",
            "--load-checkpoint",
            "source.pt",
            "--output-dir",
            "out",
            "--token-objective",
            "dtm",
            "--dtm-reference-update",
            "frozen_source",
        ],
    )
    args = train_drm_rl_module.parse_args()
    assert args.dtm_reference_update == "frozen_source"

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    base_launcher = (scripts / "run_gh200_w2048_dtm_rl.sh").read_text(
        encoding="utf-8"
    )
    wrapper = (
        scripts / "run_gh200_w2048_frozen_source_rehearsal_rl.sh"
    ).read_text(encoding="utf-8")
    assert '--dtm-reference-update "$REFERENCE_UPDATE"' in base_launcher
    assert "DRM_DTM_REFERENCE_UPDATE=frozen_source" in wrapper
    assert 'DRM_DTM_ARMS="h0 h05"' in wrapper
    assert "SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE" in wrapper
    assert "FROZEN_SOURCE_REHEARSAL_COMPLETE" in wrapper


def test_token_exact_anneal_cli_defaults_are_backward_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_drm_rl.py",
            "--source-config",
            "source.yaml",
            "--load-checkpoint",
            "source.pt",
            "--output-dir",
            "out",
        ],
    )
    args = train_drm_rl_module.parse_args()
    assert args.token_exact_anneal_start_fraction == 1.0
    assert args.token_exact_anneal_end_fraction == 1.0


def test_dtm_metadata_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="dtm",
        on_policy_elbo_coef=0.0,
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == (
        "variance-controlled categorical Discrete Tilt Matching adaptation"
    )


@pytest.mark.parametrize(
    ("verifier", "expected"),
    [
        ("exact", "verified trajectory-derived on-policy self-distillation"),
        (
            "cell_validity",
            "soft-verified trajectory-derived on-policy self-distillation",
        ),
        ("none", "unverified trajectory-derived on-policy self-distillation"),
    ],
)
def test_dopsd_metadata_algorithm_name_identifies_verifier(
    verifier: str, expected: str
) -> None:
    args = SimpleNamespace(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="dopsd",
        dopsd_verifier=verifier,
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == expected


def test_rl_metadata_defaults_to_evaluator_decoded_exact_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_drm_rl.py",
            "--source-config",
            "source.yaml",
            "--load-checkpoint",
            "source.pt",
            "--output-dir",
            str(tmp_path),
        ],
    )
    args = train_drm_rl_module.parse_args()
    config = SimpleNamespace(
        model_dump=lambda: {}, optimizer="adamw", arch=SimpleNamespace()
    )
    config.arch.diffusion_num_inference_steps = 16
    _write_run_metadata(args, config)
    metadata = json.loads((tmp_path / "rl_run.json").read_text())
    assert metadata["exact_reward_semantics"] == (
        "evaluator_maximum_color_rectangle_at_augmented_output_origin"
    )
    assert metadata["exact_reward_mode"] == "decoded"
    assert metadata["decoded_exact_bonus_weight"] == 0.0


def test_rl_metadata_records_hierarchical_decoded_exact_bonus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_drm_rl.py",
            "--source-config",
            "source.yaml",
            "--load-checkpoint",
            "source.pt",
            "--output-dir",
            str(tmp_path),
            "--exact-reward-mode",
            "content_only",
            "--decoded-exact-bonus-weight",
            "0.5",
        ],
    )
    args = train_drm_rl_module.parse_args()
    config = SimpleNamespace(
        model_dump=lambda: {}, optimizer="adamw", arch=SimpleNamespace()
    )
    config.arch.diffusion_num_inference_steps = 16
    _write_run_metadata(args, config)
    metadata = json.loads((tmp_path / "rl_run.json").read_text())
    assert metadata["exact_reward_mode"] == "content_only"
    assert metadata["decoded_exact_bonus_weight"] == 0.5


def test_spg_metadata_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="spg",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == (
        "SPG sandwiched terminal-grid diffusion policy optimization"
    )


def test_espo_metadata_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="espo",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == "ESPO clipped sequence-ELBO policy optimization"


@pytest.mark.parametrize(
    ("objective", "expected"),
    [
        ("wd1", "wd1 ratio-free weighted diffusion policy optimization"),
        ("wd1_stepwise", "wd1++ denoising-stepwise weighted policy optimization"),
    ],
)
def test_wd1_metadata_algorithm_names_are_explicit(
    objective: str,
    expected: str,
) -> None:
    args = SimpleNamespace(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective=objective,
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == expected


def test_pass_at_two_algorithm_names_distinguish_hybrid_and_exact() -> None:
    base = dict(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
        pass_at_k=2,
    )
    hybrid = SimpleNamespace(**base, pass_at_k_exact_coef=0.5)
    exact = SimpleNamespace(**base, pass_at_k_exact_coef=1.0)

    assert _algorithm_name(hybrid) == (
        "blended direct Pass@2 exact-verifier and shaped-reward policy optimization"
    )
    assert _algorithm_name(exact) == (
        "direct Pass@2 exact-verifier policy optimization"
    )


def test_binary_sign_algorithm_names_distinguish_hybrid_and_exact() -> None:
    base = dict(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
        pass_at_k_exact_coef=0.0,
    )
    hybrid = SimpleNamespace(**base, binary_sign_exact_coef=0.5)
    exact = SimpleNamespace(**base, binary_sign_exact_coef=1.0)

    assert _algorithm_name(hybrid) == (
        "blended fixed-baseline binary Sign exact-verifier and shaped-reward "
        "policy optimization"
    )
    assert _algorithm_name(exact) == (
        "fixed-baseline binary Sign exact-verifier policy optimization"
    )


def test_rl_zvp_algorithm_names_distinguish_hybrid_and_exact() -> None:
    base = dict(
        tree_objective="none",
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
    )
    hybrid = SimpleNamespace(**base, rl_zvp_exact_coef=0.5)
    exact = SimpleNamespace(**base, rl_zvp_exact_coef=1.0)

    assert _algorithm_name(hybrid) == (
        "blended RL-ZVP entropy-guided exact and shaped-reward policy optimization"
    )
    assert _algorithm_name(exact) == (
        "RL-ZVP entropy-guided zero-variance exact policy optimization"
    )


def test_passk_monte_carlo_critic_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        critic_gae_coef=0.1,
        critic_credit_mode="passk_mc_exact",
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == (
        "Monte-Carlo Pass@K exact prefix-critic policy optimization"
    )


def test_turning_point_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        critic_gae_coef=0.0,
        view_credit_mode="generalized",
        rollout_position_order="sampled",
        stepwise_advantage_coef=1.0,
        stepwise_credit_mode="turning_point_one_shot",
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == (
        "TP-GRPO-inspired retained-boundary one-shot process credit"
    )
    args.stepwise_credit_mode = "adjacent_one_shot"
    assert _algorithm_name(args) == (
        "adjacent retained-boundary one-shot process credit control"
    )
    args.stepwise_credit_mode = "joint_adjacent_one_shot"
    assert _algorithm_name(args) == (
        "Stepwise-Flow-GRPO-inspired jointly normalized one-shot denoising gains"
    )


def test_denoising_process_reward_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        critic_gae_coef=0.0,
        view_credit_mode="generalized",
        rollout_position_order="sampled",
        stepwise_advantage_coef=0.0,
        denoising_process_reward_coef=1.0,
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )
    assert _algorithm_name(args) == (
        "exact-gated denoising process reward shaped group-relative REINFORCE"
    )


def test_passk_monte_carlo_critic_update_is_finite_and_changes_head() -> None:
    torch.manual_seed(3)
    critic = PathStateCritic(input_dim=5, hidden_dim=8)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    features = torch.randn(3, 4, 5)
    exact = torch.tensor([1.0, 0.0, 1.0, 0.0])
    before = [parameter.detach().clone() for parameter in critic.parameters()]

    metrics = _critic_passk_mc_update(
        critic,
        optimizer,
        features,
        exact,
        target_k=4,
        brier_coef=1.0,
        prompt_anchor_coef=1.0,
        epochs=1,
    )

    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["critic/grad_norm"] > 0
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, critic.parameters(), strict=True)
    )


def test_prepare_passk_critic_installs_unscaled_exact_boundary_credit() -> None:
    class _FixedPassKCritic(nn.Module):
        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return torch.logit(features[..., 0])

    records = []
    for step, values in enumerate(((0.20, 0.80), (0.35, 0.70), (0.50, 0.60))):
        records.append(
            BoundaryRecord(
                step_index=step,
                timestep=step,
                decode_latent=torch.empty(0),
                scratchpad_latent=torch.empty(0),
                outer_timestep=torch.empty(0),
                mask_fraction=torch.empty(0),
                tokens=torch.empty(0, dtype=torch.long),
                position_order=torch.empty(0, dtype=torch.long),
                keep_count=0,
                critic_features=torch.tensor(values).unsqueeze(-1),
            )
        )
    result = RolloutResult(
        records=records,
        predictions=torch.empty(2, 0, dtype=torch.long),
        rewards=torch.zeros(2),
        advantages=torch.zeros(2),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([False]),
        reward_metrics={"exact": torch.tensor([1.0, 0.0])},
        rollout_token_log_prob=torch.zeros(2),
        rollout_position_log_prob=torch.zeros(2),
        rollout_entropy=torch.zeros(2),
    )

    features, metrics = _prepare_critic_passk_mc(
        result,
        _FixedPassKCritic(),
        device=torch.device("cpu"),
        target_k=4,
        terminal_correction_coef=1.0,
    )

    assert features.shape == (3, 2, 1)
    torch.testing.assert_close(
        result.critic_gae_advantages,
        torch.tensor([[0.65, -0.70], [0.65, -0.70], [0.50, -0.60]]),
    )
    assert result.critic_gae_active_groups.all()
    assert metrics["critic/pass_k"] == 4.0


@pytest.mark.parametrize(
    ("normalization", "expected"),
    [
        ("group_std", "TA-GRPO-inspired symmetry-pooled GRPO"),
        ("center_only", "TA-GRPO-inspired symmetry-pooled center-only Dr. GRPO"),
    ],
)
def test_transform_augmented_algorithm_names_are_explicit(
    normalization: str, expected: str
) -> None:
    args = SimpleNamespace(
        tree_objective="none",
        pass_at_k_exact_coef=0.0,
        fixed_state_step_coef=0.0,
        view_credit_mode="transform_pooled",
        view_pool_normalization=normalization,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )

    assert _algorithm_name(args) == expected


def test_fixed_raster_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        tree_objective="none",
        pass_at_k_exact_coef=0.0,
        fixed_state_step_coef=0.0,
        view_credit_mode="generalized",
        rollout_position_order="raster",
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        policy_epochs=1,
    )

    assert _algorithm_name(args) == "JustGRPO-inspired fixed-raster exploration GRPO"


def test_spg_launcher_is_serialized_and_prespecifies_bound_screen() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_spg_rl.sh"
    ).read_text(encoding="utf-8")

    assert "drm_w2048_step1600k_ttt5k_dtm_rl_20260809" in launcher
    assert "DTM_RL_COMPLETE" in launcher
    assert "ARMS=(elbo mix eubo)" in launcher
    assert "[elbo]=0" in launcher
    assert "[mix]=0.5" in launcher
    assert "[eubo]=1" in launcher
    assert "EUBO_BETA=1.5" in launcher
    assert "MASK_SAMPLES=4" in launcher
    assert "--udm-timestep-region uniform" in launcher


def test_pkpo_launcher_targets_top_two_and_serializes_consolidation() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_pkpo_rl.sh"
    ).read_text(encoding="utf-8")

    assert "drm_w2048_step1600k_ttt5k_spg_rl_20260810" in launcher
    assert "SPG_RL_COMPLETE" in launcher
    assert "ARMS=(scalar hybrid exact)" in launcher
    assert "TARGET_K=2" in launcher
    assert "GROUP_SIZE=8" in launcher
    assert launcher.count("--exact-reward-mode decoded") == 2
    assert "exact_reward_mode=decoded" in launcher
    assert "m['exact_reward_mode']=='decoded'" in launcher
    assert "[scalar]=0" in launcher
    assert "[hybrid]=0.5" in launcher
    assert "[exact]=1" in launcher
    assert "consolidation_gate_passed" in launcher
    assert "PKPO_CONSOLIDATION_SKIPPED" in launcher


def test_transform_augmented_launcher_is_pooled_matched_and_serialized() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_transform_augmented_grpo.sh"
    ).read_text(encoding="utf-8")

    assert "ROW_ALIGNED_GRPO_COMPLETE" in launcher
    assert "PKPO_RL_COMPLETE" in launcher
    assert "--augmentation-view-mode row_aligned" in launcher
    assert '--view-credit-mode "$credit"' in launcher
    assert "paper_equation_3_joint_advantages=true" in launcher
    assert "paper_equation_4_original_prompt_ratio_anchoring=false" in launcher
    assert "ta_grpo_original_prompt_ratio_anchoring" in launcher
    assert "local_group_std" in launcher
    assert "ta_group_std" in launcher
    assert "ta_center_only" in launcher
    assert "ta_center_row05" in launcher
    assert (
        "rl_rollout_rows_per_update=$((PROMPT_BATCH * GROUP_SIZE * "
        "AUGMENTATION_VIEWS))" in launcher
    )
    assert "TA_GRPO_COMPLETE" in launcher


def test_dtreerpo_distill_launcher_is_gated_matched_and_finally_serialized() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_dtreerpo_distill_rl.sh"
    ).read_text(encoding="utf-8")

    assert "WD1_COMPLETE" in launcher
    assert "TREE_TMPO_RL_COMPLETE" in launcher
    assert "bottom_up > terminal and bottom_up >= control" in launcher
    assert "official_code_commit=3eb6f215184bd078e948651539ce046133a68174" in launcher
    assert "--tree-objective bottom_up" in launcher
    assert "--tree-self-distill-lambda-max 0.003" in launcher
    assert "--tree-self-distill-gamma 2" in launcher
    assert "--tree-self-distill-tau-max 2" in launcher
    assert "--tree-self-distill-tau-beta 0.7" in launcher
    assert "MILESTONES=(25 50 75 100)" in launcher
    assert "DTREERPO_DISTILL_COMPLETE" in launcher
    assert "DTREERPO_DISTILL_SKIPPED" in launcher


def test_fixed_raster_launcher_decomposes_position_loss_and_order() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_fixed_raster_grpo.sh"
    ).read_text(encoding="utf-8")

    assert "TA_GRPO_COMPLETE" in launcher
    assert "sampled_joint sampled 1.0" in launcher
    assert "sampled_token_only sampled 0.0" in launcher
    assert "raster_token_only raster 0.0" in launcher
    assert '--rollout-position-order "$order"' in launcher
    assert "adaptation=16-step scheduled raster prefixes" in launcher
    assert "inference=native random and confidence parallel DRM" in launcher
    assert "FIXED_RASTER_GRPO_COMPLETE" in launcher


def test_dvla_launcher_is_token_only_and_full_path_matched() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_dvla_token_trajectory_rl.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher
    assert "position_coefficient=0" in launcher
    assert "--position-coef 0" in launcher
    assert "for boundaries in 4 16" in launcher
    assert '--gradient-boundaries "$boundaries"' in launcher
    assert "matched_control_token_only_gb" in launcher
    assert "input_denoising_lite_annealed_aux_token_only_gb" in launcher
    assert "query_selected_arm':False" in launcher
    assert "DVLA_TOKEN_TRAJECTORY_RL_COMPLETE" in launcher


def test_espo_launcher_serializes_and_decomposes_reuse_and_k2() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_espo_rl.sh"
    ).read_text(encoding="utf-8")

    assert "FIXED_RASTER_GRPO_COMPLETE" in launcher
    assert "elbo_one_update 1 0" in launcher
    assert "espo_two_no_kl 2 0" in launcher
    assert "espo_two_k2 2 0.01" in launcher
    assert "stable_drl_two_k2 2 0.01 stable_drl" in launcher
    assert "--espo-surrogate-mode stable_drl" in launcher
    assert "for candidate in 8 16 24" in launcher
    assert "rollout_rows_per_second" in launcher
    assert "max_cuda_memory_reserved_gib" in launcher
    assert "--token-objective espo" in launcher
    assert "--espo-mask-samples 2" in launcher
    assert "--sft-coef 0" in launcher
    assert "optimizer_updates" in launcher
    assert "ESPO_COMPLETE" in launcher


def test_wd1_launcher_serializes_and_decomposes_core_choices() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_wd1_rl.sh"
    ).read_text(encoding="utf-8")

    assert "ESPO_COMPLETE" in launcher
    assert "wd1_global1 wd1 global 1" in launcher
    assert "wd1_group1 wd1 group 1" in launcher
    assert "wd1_group2 wd1 group 2" in launcher
    assert "wd1pp_group1 wd1_stepwise group 1" in launcher
    assert "--wd1-mask-samples 1" in launcher
    assert "--gradient-boundary-selection random_uniform_all" in launcher
    assert "MILESTONES=(10 20 50)" in launcher
    assert "optimizer_updates" in launcher
    assert "WD1_COMPLETE" in launcher


def test_grow_launcher_is_serialized_and_prespecifies_anchor_sweep() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_grow_rl.sh"
    ).read_text(encoding="utf-8")

    assert "drm_w2048_step1600k_lift_inspired_ttt_20260809" in launcher
    assert "LIFT_INSPIRED_TTT_COMPLETE" in launcher
    assert "ARMS=(kl001 kl0025 kl01)" in launcher
    assert "[kl001]=0.01" in launcher
    assert "[kl0025]=0.025" in launcher
    assert "[kl01]=0.1" in launcher
    assert "--token-objective grow" in launcher
    assert launcher.count("--grow-mask-samples 3") == 2
    assert "--position-coef 0 --entropy-coef 0" in launcher
    assert "MILESTONES=(25 50 100 200)" in launcher
    assert "random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell" in launcher


def test_trafl_replay_starts_at_centered_reward_residual_and_backpropagates() -> None:
    model = _TraFLReplayDRM()
    reference = _TraFLReplayDRM()
    reference.load_state_dict(model.state_dict())
    reference.requires_grad_(False)
    normalizer = TrajectoryFlowNormalizer(2, hidden_dim=4)
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    predictions = torch.tensor([[2, 1, 0, 0], [3, 1, 0, 0]])
    result = RolloutResult(
        records=[],
        predictions=predictions,
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _trafl_backward(
        model,
        reference,
        normalizer,
        batch,
        result,
        group_size=2,
        beta=1.0,
        mask_samples=4,
        generator=torch.Generator().manual_seed(43),
    )

    assert metrics["trafl_loss"] == pytest.approx(0.25)
    assert metrics["trafl_score_delta"] == pytest.approx(0.0, abs=1e-6)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0
    assert all(parameter.grad is None for parameter in reference.parameters())
    assert normalizer.network[-1].weight.grad is not None
    assert normalizer.network[-1].weight.grad.norm() > 0


def test_udm_forward_corruption_matches_scheduler_and_is_reproducible() -> None:
    model = _TraFLReplayDRM()
    candidates = torch.tensor([[2, 1, 0, 0], [3, 1, 2, 0]])
    first = _sample_udm_forward_corruptions(
        model,
        candidates,
        samples=3,
        timestep_region="high_noise",
        generator=torch.Generator().manual_seed(109),
    )
    second = _sample_udm_forward_corruptions(
        model,
        candidates,
        samples=3,
        timestep_region="high_noise",
        generator=torch.Generator().manual_seed(109),
    )
    for left, right in zip(first, second):
        torch.testing.assert_close(left, right)
    masks, clocks, timesteps = first
    assert masks.shape == (3, 2, 4)
    assert torch.all((5 <= timesteps) & (timesteps < 10))
    torch.testing.assert_close(clocks, timesteps / 9)
    eligible = candidates.ne(0) & candidates.ne(4)
    assert not (masks & ~eligible.unsqueeze(0)).any()


def test_udm_very_high_noise_uses_scheduler_mask_ratio_threshold() -> None:
    model = _TraFLReplayDRM()
    candidates = torch.tensor([[2, 1, 0, 0], [3, 1, 2, 0]])
    masks, clocks, timesteps = _sample_udm_forward_corruptions(
        model,
        candidates,
        samples=16,
        timestep_region="very_high_noise",
        generator=torch.Generator().manual_seed(110),
    )

    scheduler = model.core.masking_scheduler
    ratios = scheduler.get_mask_ratios(timesteps)
    assert masks.shape == (16, 2, 4)
    assert torch.all(ratios >= 0.8)
    assert torch.all((8 <= timesteps) & (timesteps < 10))
    torch.testing.assert_close(clocks, timesteps / 9)


def test_udm_final_action_grpo_backpropagates_reward_direction() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _udm_grpo_backward(
        model,
        batch,
        result,
        mask_samples=3,
        timestep_region="high_noise",
        generator=torch.Generator().manual_seed(117),
    )

    assert metrics["udm_active_fraction"] > 0
    assert 0.5 <= metrics["udm_mask_fraction"] <= 1.0
    assert 5 <= metrics["udm_timestep"] < 10
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    # Positive reward raises token 2 likelihood; negative reward lowers token 3.
    assert model.core.logits.grad[..., 2].sum() < 0
    assert model.core.logits.grad[..., 3].sum() > 0


def test_spg_backward_uses_sandwiched_scores_and_backpropagates() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _spg_backward(
        model,
        batch,
        result,
        mask_samples=3,
        timestep_region="high_noise",
        eubo_beta=1.5,
        mixture_weight=0.5,
        generator=torch.Generator().manual_seed(117),
    )

    assert metrics["spg_active_fraction"] > 0
    assert metrics["spg_token_coverage"] > 0
    assert metrics["spg_eubo_score"] >= metrics["spg_elbo_score"]
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_slim_empty_mask_fallback_is_reproducible_and_eligible() -> None:
    candidates = torch.tensor([[2, 0, 0, 0], [3, 1, 2, 0]])
    masks = torch.zeros(3, 2, 4, dtype=torch.bool)
    first = _ensure_nonempty_completion_masks(
        masks,
        candidates,
        mask_token_id=4,
        generator=torch.Generator().manual_seed(118),
    )
    second = _ensure_nonempty_completion_masks(
        masks,
        candidates,
        mask_token_id=4,
        generator=torch.Generator().manual_seed(118),
    )
    torch.testing.assert_close(first, second)
    assert first.sum(dim=2).eq(1).all()
    eligible = candidates.ne(0) & candidates.ne(4)
    assert not (first & ~eligible.unsqueeze(0)).any()


def test_slim_grpo_uses_quadrature_and_unnormalized_reward_direction() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        # Deliberately unrelated: SLIM must use raw centered rewards instead.
        advantages=torch.tensor([-7.0, 7.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _slim_grpo_backward(
        model,
        batch,
        result,
        group_size=2,
        quadrature_nodes=3,
        clip_low=0.1,
        clip_high=0.1,
        kl_coefficient=0.01,
        generator=torch.Generator().manual_seed(121),
    )

    assert metrics["slim_ratio"] == pytest.approx(1.0)
    assert metrics["slim_clipped_fraction"] == 0.0
    assert metrics["slim_k3"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["slim_active_fraction"] == 1.0
    assert metrics["slim_advantage_abs_mean"] == pytest.approx(0.5)
    assert 0 < metrics["slim_timestep"] < 9
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    # Positive reward raises token 2 likelihood; negative reward lowers token 3.
    assert model.core.logits.grad[..., 2].sum() < 0
    assert model.core.logits.grad[..., 3].sum() > 0


def test_slim_grpo_caches_behavior_before_minibatch_optimizer_updates() -> None:
    model = _TraFLReplayDRM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    batch = {
        "inputs": torch.tensor(
            [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]]
        ),
        "labels": torch.zeros(4, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor(
            [
                [2, 1, 2, 0],
                [3, 1, 3, 0],
                [2, 1, 2, 0],
                [3, 1, 3, 0],
            ]
        ),
        rewards=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        advantages=torch.zeros(4),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        continuous_time_advantages=None,
        continuous_time_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True, True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(4, 0),
        rollout_position_log_prob=torch.empty(4, 0),
        rollout_entropy=torch.empty(4, 0),
    )

    metrics = _slim_grpo_update(
        model,
        [optimizer],
        batch,
        result,
        group_size=2,
        quadrature_nodes=3,
        minibatch_size=2,
        clip_low=1e-4,
        clip_high=1e-4,
        kl_coefficient=0.01,
        max_grad_norm=10.0,
        generator=torch.Generator().manual_seed(122),
    )

    assert metrics["slim_optimizer_updates"] == 2
    assert metrics["slim_minibatch_size"] == 2
    assert metrics["slim_ratio"] != pytest.approx(1.0)
    assert metrics["slim_clipped_fraction"] > 0
    assert metrics["slim_k3"] > 0
    assert metrics["slim_grad_norm"] > 0


def test_espo_reuses_behavior_sequence_scores_and_updates_twice() -> None:
    model = _TraFLReplayDRM()
    reference = _TraFLReplayDRM()
    reference.load_state_dict(model.state_dict())
    reference.requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        # ESPO must derive RLOO credit from rewards, not reuse this tensor.
        advantages=torch.tensor([-9.0, 9.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _espo_update(
        model,
        [optimizer],
        reference,
        batch,
        result,
        group_size=2,
        iterations=2,
        mask_samples=2,
        clip_low=1e-4,
        clip_high=1e-4,
        kl_coefficient=0.01,
        max_grad_norm=10.0,
        generator=torch.Generator().manual_seed(123),
    )

    assert metrics["espo_optimizer_updates"] == 2
    assert metrics["espo_mask_samples"] == 2
    assert metrics["espo_advantage_abs_mean"] == pytest.approx(1.0)
    assert metrics["espo_ratio"] != pytest.approx(1.0)
    assert metrics["espo_ratio_std"] > 0
    assert metrics["espo_log_ratio_abs_max"] > 0
    assert metrics["espo_ratio_outside_clip_fraction"] > 0
    assert metrics["espo_clipped_fraction"] > 0
    assert metrics["espo_conditional_clip_bypass_fraction"] >= 0
    assert 0 < metrics["espo_importance_ess_fraction"] <= 1
    assert 0 < metrics["espo_importance_max_weight"] <= 1
    assert metrics["espo_k2"] > 0
    assert metrics["espo_grad_norm"] > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_wd1_final_completion_loss_backpropagates_ratio_free_weights() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([-8.0, 8.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _wd1_backward(
        model,
        batch,
        result,
        group_size=2,
        temperature=1.0,
        normalization="group",
        mask_samples=2,
        generator=torch.Generator().manual_seed(124),
    )

    assert metrics["wd1_stepwise"] == 0
    assert metrics["wd1_weight_difference_abs_mean"] > 0
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_gempo_final_completion_loss_backpropagates_signed_weights() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([-8.0, 8.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _gempo_backward(
        model,
        batch,
        result,
        population_group_size=2,
        temperature=0.5,
        negative_floor=-0.25,
        mask_samples=2,
        generator=torch.Generator().manual_seed(125),
    )

    assert metrics["gempo_negative_mass"] > 0
    assert metrics["gempo_positive_mass"] > 1
    assert metrics["gempo_negative_fraction"] > 0
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_gempo_transform_pool_normalizes_all_symmetry_views_together() -> None:
    assert _gempo_population_group_size(
        group_size=4,
        augmentation_views=2,
        view_credit_mode="transform_pooled",
    ) == 8
    assert _gempo_population_group_size(
        group_size=4,
        augmentation_views=2,
        view_credit_mode="generalized",
    ) == 4


def test_gempo_transform_pool_is_the_only_multiview_gempo_contract() -> None:
    text = (Path(__file__).resolve().parents[1] / "train_drm_rl.py").read_text()
    assert 'args.token_objective == "gempo"' in text
    assert 'args.augmentation_view_mode in {"full", "row_aligned"}' in text
    assert 'args.view_credit_mode == "transform_pooled"' in text
    assert "and not gempo_transform_pool" in text


def test_wd1_stepwise_scores_native_intermediate_completion() -> None:
    model = _WD1ReplayDRM()
    candidates = torch.zeros(2, 900, dtype=torch.long)
    candidates[0, 0] = 2
    candidates[1, 0] = 3
    labels = torch.full((2, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, 0] = 2
    record = BoundaryRecord(
        step_index=7,
        timestep=5,
        decode_latent=torch.zeros(2, 901, 2),
        scratchpad_latent=torch.zeros(2, 901, 2),
        outer_timestep=torch.full((2,), 0.5),
        mask_fraction=torch.ones(2),
        tokens=candidates,
        position_order=torch.arange(900).expand(2, -1),
        keep_count=450,
        state_tokens=torch.full((2, 900), 4, dtype=torch.long),
    )
    result = RolloutResult(
        records=[record],
        predictions=candidates,
        rewards=torch.zeros(2),
        advantages=torch.zeros(2),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )
    batch = {"inputs": torch.zeros(2, 900, dtype=torch.long), "labels": labels}

    metrics = _wd1_stepwise_backward(
        model,
        batch,
        result,
        group_size=2,
        temperature=1.0,
        normalization="group",
    )

    assert metrics["wd1_stepwise"] == 1
    assert metrics["wd1_intermediate_exact"] == pytest.approx(0.5)
    assert metrics["wd1_intermediate_cell_accuracy"] == pytest.approx(0.5)
    assert metrics["wd1_weight_difference_abs_mean"] > 0
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()


def test_on_policy_elbo_self_distillation_reinforces_every_sample() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _on_policy_elbo_self_distill_backward(
        model,
        batch,
        result,
        coefficient=0.05,
        mask_samples=3,
        timestep_region="high_noise",
        generator=torch.Generator().manual_seed(119),
    )

    assert metrics["dipod_elbo_loss"] > 0
    assert metrics["dipod_active_fraction"] > 0
    assert 0.5 <= metrics["dipod_mask_fraction"] <= 1.0
    assert 5 <= metrics["dipod_timestep"] < 10
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    # Unlike GRPO, the unweighted ELBO term reinforces both on-policy samples,
    # including the one with negative verifier advantage.
    assert model.core.logits.grad[..., 2].sum() < 0
    assert model.core.logits.grad[..., 3].sum() < 0


def test_on_policy_elbo_quadrature_fixes_time_and_retains_stochastic_masks() -> None:
    model = _TraFLReplayDRM()
    candidates = torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]])
    masks, clocks, timesteps, weights = (
        _sample_on_policy_elbo_forward_corruptions(
            model,
            candidates,
            samples=3,
            timestep_region="quadrature_uniform",
            generator=torch.Generator().manual_seed(120),
        )
    )

    assert masks.shape == (3, 2, 4)
    assert clocks.shape == (3, 2)
    assert timesteps.shape == (3, 2)
    assert torch.equal(timesteps[:, 0], timesteps[:, 1])
    assert torch.all(timesteps[1:] > timesteps[:-1])
    assert weights.tolist() == pytest.approx([5 / 18, 4 / 9, 5 / 18])
    assert weights.sum() == pytest.approx(1.0)
    assert masks[:, :, -1].eq(False).all()


def test_vgrpo_corruptions_share_basis_within_stratified_groups() -> None:
    model = _TraFLReplayDRM()
    candidates = torch.tensor(
        [
            [2, 1, 2, 0],
            [2, 1, 2, 0],
            [3, 1, 3, 0],
            [3, 1, 3, 0],
        ]
    )
    masks, clocks, timesteps, weights = (
        _sample_vgrpo_group_shared_stratified_corruptions(
            model,
            candidates,
            group_size=2,
            samples=2,
            generator=torch.Generator().manual_seed(2604),
        )
    )

    assert masks.shape == (2, 4, 4)
    assert clocks.shape == timesteps.shape == (2, 4)
    assert torch.equal(timesteps[:, 0], timesteps[:, 1])
    assert torch.equal(timesteps[:, 2], timesteps[:, 3])
    assert torch.equal(masks[:, 0], masks[:, 1])
    assert torch.equal(masks[:, 2], masks[:, 3])
    assert timesteps[0].lt(5).all()
    assert timesteps[1].ge(5).all() and timesteps[1].lt(10).all()
    assert masks[:, :, -1].eq(False).all()
    assert weights.tolist() == pytest.approx([0.5, 0.5])


def test_vgrpo_uniform_corruptions_share_basis_only_within_groups() -> None:
    model = _TraFLReplayDRM()
    candidates = torch.tensor(
        [
            [2, 1, 2, 0],
            [2, 1, 2, 0],
            [3, 1, 3, 0],
            [3, 1, 3, 0],
        ]
    )
    masks, clocks, timesteps, weights = (
        _sample_vgrpo_group_shared_uniform_corruptions(
            model,
            candidates,
            group_size=2,
            samples=4,
            generator=torch.Generator().manual_seed(2605),
        )
    )

    assert masks.shape == (4, 4, 4)
    assert clocks.shape == timesteps.shape == (4, 4)
    assert torch.equal(timesteps[:, 0], timesteps[:, 1])
    assert torch.equal(timesteps[:, 2], timesteps[:, 3])
    assert torch.equal(masks[:, 0], masks[:, 1])
    assert torch.equal(masks[:, 2], masks[:, 3])
    assert not torch.equal(timesteps[:, 0], timesteps[:, 2])
    assert masks[:, :, -1].eq(False).all()
    assert weights.tolist() == pytest.approx([0.25] * 4)


@pytest.mark.parametrize(
    ("group_size", "samples", "message"),
    [(3, 2, "complete contiguous"), (2, 11, "at most one stratum")],
)
def test_vgrpo_corruptions_reject_invalid_group_or_strata(
    group_size: int, samples: int, message: str
) -> None:
    model = _TraFLReplayDRM()
    candidates = torch.tensor(
        [[2, 1, 2, 0], [2, 1, 2, 0], [3, 1, 3, 0], [3, 1, 3, 0]]
    )
    with pytest.raises(ValueError, match=message):
        _sample_vgrpo_group_shared_stratified_corruptions(
            model,
            candidates,
            group_size=group_size,
            samples=samples,
            generator=torch.Generator().manual_seed(2604),
        )


def test_on_policy_elbo_quadrature_backward_is_finite() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0], [3, 1, 3, 0]]),
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _on_policy_elbo_self_distill_backward(
        model,
        batch,
        result,
        coefficient=0.05,
        mask_samples=3,
        timestep_region="quadrature_uniform",
        generator=torch.Generator().manual_seed(122),
    )

    assert metrics["dipod_elbo_loss"] > 0
    assert 0 < metrics["dipod_timestep"] < 9
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()


def test_zero_on_policy_elbo_is_rng_and_gradient_inert() -> None:
    model = _TraFLReplayDRM()
    batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    result = RolloutResult(
        records=[],
        predictions=torch.tensor([[2, 1, 2, 0]]),
        rewards=torch.tensor([0.0]),
        advantages=torch.tensor([0.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([False]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(1, 0),
        rollout_position_log_prob=torch.empty(1, 0),
        rollout_entropy=torch.empty(1, 0),
    )
    generator = torch.Generator().manual_seed(121)
    before = generator.get_state().clone()

    metrics = _on_policy_elbo_self_distill_backward(
        model,
        batch,
        result,
        coefficient=0.0,
        mask_samples=3,
        timestep_region="uniform",
        generator=generator,
    )

    assert metrics == {
        "dipod_elbo_loss": 0.0,
        "dipod_elbo_log_prob": 0.0,
        "dipod_active_fraction": 0.0,
        "dipod_mask_fraction": 0.0,
        "dipod_timestep": 0.0,
    }
    assert torch.equal(generator.get_state(), before)
    assert model.core.logits.grad is None


def test_rspo_replay_starts_as_advantage_weighted_update() -> None:
    model = _TraFLReplayDRM()
    reference = _TraFLReplayDRM()
    reference.load_state_dict(model.state_dict())
    reference.requires_grad_(False)
    batch = {
        "inputs": torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]]),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    predictions = torch.tensor([[2, 1, 0, 0], [3, 1, 0, 0]])
    result = RolloutResult(
        records=[],
        predictions=predictions,
        rewards=torch.tensor([1.0, 0.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.empty(2, 0),
        rollout_position_log_prob=torch.empty(2, 0),
        rollout_entropy=torch.empty(2, 0),
    )

    metrics = _rspo_backward(
        model,
        reference,
        batch,
        result,
        group_size=2,
        feedback_scale=0.01,
        mask_samples=2,
        generator=torch.Generator().manual_seed(43),
    )

    assert metrics["rspo_loss"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["rspo_relative_score"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["rspo_feedback_abs"] == pytest.approx(1.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_gdsd_policy_replay_starts_at_matched_behavior_and_backpropagates() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        logits = model.core.logits.expand(2, -1, -1)
        actions = sample_actions(
            logits,
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(31),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=2,
        state_tokens=torch.full((2, 4), 4, dtype=torch.long),
        proposal_log_probs=actions.token_log_probs_by_value,
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="gdsd_tlc",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
    )

    assert metrics["gdsd_tlc_loss"] == pytest.approx(0.25)
    assert metrics["gdsd_score_delta"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["gdsd_residual"] == pytest.approx(0.5)
    assert metrics["gdsd_active_fraction"] == pytest.approx(1.0)
    assert model.core.last_input_denoising_bypass is True
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_holder_policy_replay_uses_retained_cell_behavior_scores() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=4,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(73),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=4,
        state_tokens=torch.full((2, 4), 4, dtype=torch.long),
        proposal_log_probs=actions.token_log_probs_by_value,
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )
    with torch.no_grad():
        model.core.logits[0, 0, 0] += 0.8
        model.core.logits[0, 1, 1] -= 0.5

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        use_gspo_clipping=True,
        holder_p=2.0,
        gspo_clip_low=0.9,
        gspo_clip_high=10.0,
    )

    assert metrics["holder_p"] == pytest.approx(2.0)
    assert metrics["holder_cell_log_ratio_std"] > 0
    assert 0 < metrics["holder_weight_ess_fraction"] <= 1
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_apmpo_policy_replay_uses_retained_cell_behavior_scores() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=4,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(173),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=4,
        state_tokens=torch.full((2, 4), 4, dtype=torch.long),
        proposal_log_probs=actions.token_log_probs_by_value,
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )
    with torch.no_grad():
        model.core.logits[0, 0, 0] += 0.8
        model.core.logits[0, 1, 1] -= 0.5

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        use_gspo_clipping=True,
        apmpo_p=0.92,
        apmpo_clip_high=10.0,
        gspo_clip_low=0.9,
        gspo_clip_high=10.0,
    )

    assert metrics["apmpo_p"] == pytest.approx(0.92)
    assert metrics["apmpo_ratio_std"] > 0
    assert 0 <= metrics["apmpo_action_clipped_fraction"] <= 1
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_pmpo_policy_replay_uses_retained_cell_behavior_scores() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=4,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(273),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=4,
        state_tokens=torch.full((2, 4), 4, dtype=torch.long),
        proposal_log_probs=actions.token_log_probs_by_value,
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )
    with torch.no_grad():
        model.core.logits[0, 0, 0] += 0.8
        model.core.logits[0, 1, 1] -= 0.5

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        use_gspo_clipping=True,
        pmpo_ess_clip_threshold=0.1,
        pmpo_log_clip=0.4,
        gspo_clip_low=0.9,
        gspo_clip_high=10.0,
    )

    assert 0.01 <= metrics["pmpo_p_mean"] <= 0.99
    assert 0 <= metrics["pmpo_clip_fraction"] <= 1
    assert 0 < metrics["pmpo_achieved_ess_fraction"] <= 1
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_rldf_replay_scores_final_clean_grid_from_recorded_state() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(41),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=2,
        state_tokens=torch.full((2, 4), 4, dtype=torch.long),
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        rldf_coef=1.0,
        rldf_probability_threshold=0.01,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
    )

    assert metrics["rldf_active_row_fraction"] == pytest.approx(1.0)
    assert metrics["rldf_active_token_fraction"] == pytest.approx(1.0)
    assert metrics["rldf_probability_retained_fraction"] == pytest.approx(1.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_latent_loop_policy_replay_backpropagates_every_inner_loop() -> None:
    model = _LatentLoopReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    tokens = torch.tensor([[2, 2, 1, 1], [3, 3, 1, 1]])
    position_order = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=tokens,
        position_order=position_order,
        keep_count=2,
    )
    result = RolloutResult(
        records=[record],
        predictions=tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.zeros(2, 1),
        rollout_position_log_prob=torch.zeros(2, 1),
        rollout_entropy=torch.zeros(2, 1),
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        latent_loop_credit_coef=1.0,
        latent_loop_weighting="uniform",
        latent_loop_progressive_alpha=1.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
    )

    assert metrics["latent_loop_count"] == pytest.approx(3.0)
    assert metrics["latent_loop_terminal_weight"] == pytest.approx(1 / 3)
    assert model.core.intermediate_logits.grad is not None
    assert model.core.final_logits.grad is not None
    assert bool(
        (model.core.intermediate_logits.grad.abs().sum(dim=(0, 2, 3)) > 0).all()
    )
    assert model.core.final_logits.grad.abs().sum() > 0


def test_token_exact_replay_logs_local_global_credit_alignment() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        logits = model.core.logits.expand(2, -1, -1)
        actions = sample_actions(
            logits,
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(20260810),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=2,
    )
    local_advantages = torch.zeros(2, 4)
    local_advantages.scatter_(
        1,
        actions.position_order[:, :2],
        torch.tensor([[1.0, -1.0], [-1.0, 1.0]]),
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=local_advantages,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.1,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
    )

    assert metrics["token_exact_alignment_active_actions"] == pytest.approx(4.0)
    assert metrics["token_exact_sign_agreement"] == pytest.approx(0.5)
    assert metrics["token_exact_sign_conflict"] == pytest.approx(0.5)
    assert metrics["token_exact_advantage_cosine"] == pytest.approx(0.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_lp_reg_policy_replay_activates_on_plausible_negative_tail() -> None:
    model = _ReplayDRM()
    with torch.no_grad():
        model.core.logits[0, :, :] = torch.tensor(
            [4.0, 2.0, 0.0, -1000.0, 0.0]
        )
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(20260810),
        )
        tokens = actions.tokens.clone()
        negative_positions = actions.position_order[1, :2]
        tokens[1, negative_positions] = 1
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=tokens,
        position_order=actions.position_order,
        keep_count=2,
    )
    result = RolloutResult(
        records=[record],
        predictions=tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        lp_reg_coef=1.0,
        lp_reg_percentile=1.0,
        lp_reg_min_p_ratio=0.02,
    )

    assert metrics["lp_reg_loss"] > 0
    assert metrics["lp_reg_negative_action_fraction"] == pytest.approx(0.5)
    assert metrics["lp_reg_tail_action_fraction"] == pytest.approx(0.5)
    assert metrics["lp_reg_active_action_fraction"] == pytest.approx(0.5)
    assert metrics["lp_reg_noise_filtered_tail_fraction"] == pytest.approx(0.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_taco_policy_replay_logs_positive_tail_without_changing_objective() -> None:
    model = _ReplayDRM()
    with torch.no_grad():
        model.core.logits[0, :, :] = torch.tensor(
            [4.0, 2.0, 0.0, -1000.0, 0.0]
        )
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(20260810),
        )
        tokens = actions.tokens.clone()
        positive_positions = actions.position_order[0, :2]
        tokens[0, positive_positions] = 3
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=tokens,
        position_order=actions.position_order,
        keep_count=2,
    )
    result = RolloutResult(
        records=[record],
        predictions=tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        taco_diagnostics=True,
    )

    assert metrics["taco_positive_action_fraction"] == pytest.approx(0.5)
    assert metrics["taco_risky_positive_action_fraction"] == pytest.approx(1.0)
    assert metrics["taco_positive_advantage_mass_risky_fraction"] == pytest.approx(
        1.0
    )
    assert 0.1 <= metrics["taco_minimum_weight"] < 0.2
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()

    taco_model = _ReplayDRM()
    with torch.no_grad():
        taco_model.core.logits.copy_(model.core.logits.detach())
    taco_metrics = _policy_backward(
        taco_model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        taco_coef=1.0,
    )
    assert taco_metrics["taco_policy_loss"] == pytest.approx(
        taco_metrics["policy_loss"]
    )
    assert taco_metrics["policy_loss"] != pytest.approx(metrics["policy_loss"])
    assert taco_model.core.logits.grad is not None
    assert torch.isfinite(taco_model.core.logits.grad).all()


def test_taco_cli_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    common = [
        "train_drm_rl.py",
        "--source-config",
        "source.yaml",
        "--load-checkpoint",
        "source.pt",
        "--output-dir",
        "out",
    ]
    monkeypatch.setattr(sys, "argv", common)
    default = train_drm_rl_module.parse_args()
    assert default.taco_coef == 0
    assert default.taco_alpha == pytest.approx(0.01)
    assert default.taco_suppression == pytest.approx(0.9)
    assert default.taco_diagnostics is False

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *common,
            "--taco-coef",
            "1",
            "--taco-alpha",
            "0.01",
            "--taco-suppression",
            "0.9",
            "--taco-diagnostics",
        ],
    )
    treatment = train_drm_rl_module.parse_args()
    assert treatment.taco_coef == 1
    assert treatment.taco_alpha == pytest.approx(0.01)
    assert treatment.taco_suppression == pytest.approx(0.9)
    assert treatment.taco_diagnostics is True


def test_rl_zvp_replay_backpropagates_on_exact_all_fail_group() -> None:
    model = _ReplayDRM()
    with torch.no_grad():
        model.core.logits[0, 0] = torch.tensor([4.0, 0.0, 0.0, 0.0, 0.0])
        model.core.logits[0, 1] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0])
        model.core.logits[0, 2] = torch.tensor([2.0, 1.0, 0.0, -1.0, 0.0])
        model.core.logits[0, 3] = torch.tensor([0.0, 1.0, 2.0, 3.0, 0.0])
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        actions = sample_actions(
            model.core.logits.expand(2, -1, -1),
            keep_count=4,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(20260918),
        )
        finite = torch.where(
            torch.isfinite(actions.token_log_probs_by_value),
            actions.token_log_probs_by_value,
            torch.zeros_like(actions.token_log_probs_by_value),
        )
        probabilities = torch.where(
            torch.isfinite(actions.token_log_probs_by_value),
            actions.token_log_probs_by_value.exp(),
            torch.zeros_like(actions.token_log_probs_by_value),
        )
        cell_entropy = -(probabilities * finite).sum(dim=-1)
        selected_entropy = cell_entropy.gather(
            1, actions.position_order[:, : actions.keep_count]
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=actions.keep_count,
        delta_token_entropy=selected_entropy,
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.zeros(2),
        advantages=torch.zeros(2),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([False]),
        reward_metrics={"exact": torch.zeros(2)},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        rl_zvp_exact_coef=1.0,
        rl_zvp_alpha=1.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        group_size=2,
    )

    assert metrics["policy_loss"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["rl_zvp_active_action_fraction"] > 0
    assert metrics["rl_zvp_token_advantage_abs"] > 0
    assert math.isfinite(metrics["rl_zvp_policy_loss"])
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_policy_replay_supports_global_token_action_normalization() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    records = []
    token_log_probs = []
    position_log_probs = []
    entropies = []
    for step_index, keep_count in enumerate((3, 1)):
        with torch.no_grad():
            actions = sample_actions(
                model.core.logits.expand(2, -1, -1),
                keep_count=keep_count,
                mask_token_id=4,
                token_temperature=1.0,
                position_temperature=1.0,
                generator=torch.Generator().manual_seed(71 + step_index),
            )
        records.append(
            _snapshot_boundary(
                step_index=step_index,
                timestep=8 - step_index,
                state=state,
                tokens=actions.tokens,
                position_order=actions.position_order,
                keep_count=keep_count,
            )
        )
        token_log_probs.append(actions.token_log_prob)
        position_log_probs.append(actions.position_log_prob)
        entropies.append(actions.token_entropy)
    result = RolloutResult(
        records=records,
        predictions=records[-1].tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.stack(token_log_probs, dim=1),
        rollout_position_log_prob=torch.stack(position_log_probs, dim=1),
        rollout_entropy=torch.stack(entropies, dim=1),
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        reinforce_token_normalization="global_action_mean",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
    )

    assert metrics["policy_loss"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["selected_token_action_count"] == pytest.approx(8.0)
    assert metrics["global_action_token_normalization"] == pytest.approx(1.0)
    assert math.isfinite(metrics["action_weighted_token_log_prob"])
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_global_token_action_normalization_cli_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = [
        "train_drm_rl.py",
        "--source-config",
        "source.yaml",
        "--load-checkpoint",
        "source.pt",
        "--output-dir",
        "out",
    ]
    monkeypatch.setattr(sys, "argv", common)
    assert (
        train_drm_rl_module.parse_args().reinforce_token_normalization
        == "boundary_mean"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + ["--reinforce-token-normalization", "global_action_mean"],
    )
    assert (
        train_drm_rl_module.parse_args().reinforce_token_normalization
        == "global_action_mean"
    )


def test_exact_augmented_action_scoring_replays_complete_boundary_actions() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    records = []
    behavior_scores = []
    token_log_probs = []
    position_log_probs = []
    entropies = []
    for step_index, keep_count in enumerate((3, 0, 4)):
        with torch.no_grad():
            actions = sample_actions(
                model.core.logits.expand(2, -1, -1),
                keep_count=keep_count,
                mask_token_id=4,
                token_temperature=1.0,
                position_temperature=1.0,
                generator=torch.Generator().manual_seed(810 + step_index),
            )
        records.append(
            _snapshot_boundary(
                step_index=step_index,
                timestep=8 - step_index,
                state=state,
                tokens=actions.tokens,
                position_order=actions.position_order,
                keep_count=keep_count,
                behavior_latent_action_log_prob=actions.latent_action_log_prob,
            )
        )
        behavior_scores.append(actions.latent_action_log_prob)
        token_log_probs.append(actions.token_log_prob)
        position_log_probs.append(actions.position_log_prob)
        entropies.append(actions.token_entropy)
    result = RolloutResult(
        records=records,
        predictions=records[-1].tokens,
        rewards=torch.tensor([1.0, -1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=torch.stack(token_log_probs, dim=1),
        rollout_position_log_prob=torch.stack(position_log_probs, dim=1),
        rollout_entropy=torch.stack(entropies, dim=1),
    )
    scale = 1 / 4
    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="reinforce",
        reinforce_action_score="exact_augmented",
        exact_augmented_action_scale=scale,
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=1.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
    )

    expected_loss = torch.stack(
        [-(result.advantages * score * scale).mean() for score in behavior_scores]
    ).mean()
    expected_score = torch.stack(behavior_scores).mean()
    assert metrics["policy_loss"] == pytest.approx(float(expected_loss))
    assert metrics["exact_augmented_action_log_prob"] == pytest.approx(
        float(expected_score)
    )
    assert metrics["exact_augmented_behavior_delta_abs"] == pytest.approx(0.0)
    assert metrics["exact_augmented_action_scoring"] == pytest.approx(1.0)
    assert model.core.last_training_mode is False
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_exact_action_replay_metrics_fail_before_optimizer_on_drift() -> None:
    _validate_exact_action_replay_metrics(
        {
            "exact_augmented_behavior_delta_abs": 0.0,
            "exact_augmented_action_scoring": 1.0,
        },
        action_score="exact_augmented",
    )
    with pytest.raises(RuntimeError, match="exceeded tolerance"):
        _validate_exact_action_replay_metrics(
            {
                "exact_augmented_behavior_delta_abs": 0.01,
                "exact_augmented_action_scoring": 1.0,
            },
            action_score="exact_augmented",
        )
    with pytest.raises(RuntimeError, match="exceeded tolerance"):
        _validate_exact_action_replay_metrics(
            {
                "exact_augmented_behavior_delta_abs": float("nan"),
                "exact_augmented_action_scoring": 1.0,
            },
            action_score="exact_augmented",
        )


def test_exact_action_replay_metrics_ignore_legacy_normalized_score() -> None:
    _validate_exact_action_replay_metrics({}, action_score="normalized")


def test_exact_augmented_action_scoring_cli_and_validation_are_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = [
        "train_drm_rl.py",
        "--source-config",
        "source.yaml",
        "--load-checkpoint",
        "source.pt",
        "--output-dir",
        "out",
        "--reinforce-action-score",
        "exact_augmented",
        "--position-coef",
        "1",
        "--entropy-coef",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", common)
    args = train_drm_rl_module.parse_args()
    assert args.reinforce_action_score == "exact_augmented"
    assert args.exact_augmented_action_scale == pytest.approx(1 / 900)
    _validate_reinforce_action_score(args)

    args.policy_epochs = 2
    with pytest.raises(ValueError, match="one-epoch"):
        _validate_reinforce_action_score(args)
    args.policy_epochs = 1
    args.token_exact_coef = 0.1
    with pytest.raises(ValueError, match="isolate likelihood"):
        _validate_reinforce_action_score(args)
    args.token_exact_coef = 0.0

    # DiSPO fixed-state credit is the deliberate third-arm treatment layered
    # onto exact augmented-action replay, not an accidental confound.
    args.fixed_state_step_coef = 0.5
    _validate_reinforce_action_score(args)


def test_only_non_relative_distillation_allows_one_trajectory_per_prompt() -> None:
    topd = SimpleNamespace(
        steps=125,
        prompt_batch_size=16,
        group_size=1,
        token_objective="topd",
    )
    _validate_rollout_batch_arguments(topd)

    dopsd = SimpleNamespace(**{**vars(topd), "token_objective": "dopsd"})
    _validate_rollout_batch_arguments(dopsd)

    ordinary = SimpleNamespace(**{**vars(topd), "token_objective": "reinforce"})
    with pytest.raises(ValueError, match="group size > 1"):
        _validate_rollout_batch_arguments(ordinary)

    grouped_topd = SimpleNamespace(**{**vars(topd), "group_size": 4})
    with pytest.raises(ValueError, match="exactly one"):
        _validate_rollout_batch_arguments(grouped_topd)

    grouped_dopsd = SimpleNamespace(**{**vars(dopsd), "group_size": 4})
    with pytest.raises(ValueError, match="exactly one"):
        _validate_rollout_batch_arguments(grouped_dopsd)


def test_global_token_action_normalization_is_fail_closed() -> None:
    args = SimpleNamespace(
        reinforce_token_normalization="global_action_mean",
        token_objective="reinforce",
        policy_epochs=1,
        gradient_boundary_selection="uniform",
        tree_objective="none",
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        lightning_nll_coef=0.0,
    )
    _validate_reinforce_token_normalization(args)

    args.gradient_boundary_selection = "random_uniform_all"
    with pytest.raises(ValueError, match="fixed uniform"):
        _validate_reinforce_token_normalization(args)
    args.gradient_boundary_selection = "uniform"

    args.continuous_time_rtg_coef = 1.0
    with pytest.raises(ValueError, match="credit-assignment"):
        _validate_reinforce_token_normalization(args)
    args.continuous_time_rtg_coef = 0.0

    args.policy_epochs = 2
    with pytest.raises(ValueError, match="one-epoch"):
        _validate_reinforce_token_normalization(args)


def test_holder_configuration_requires_isolated_multi_epoch_replay() -> None:
    args = SimpleNamespace(
        holder_p_start=2.0,
        holder_p_end=-2.0,
        token_objective="reinforce",
        policy_epochs=4,
        tree_objective="none",
        reinforce_token_normalization="boundary_mean",
        lp_reg_coef=0.0,
        taco_coef=0.0,
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        rl_zvp_exact_coef=0.0,
        rldf_coef=0.0,
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        denoising_process_reward_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        lightning_nll_coef=0.0,
        latent_loop_credit_coef=0.0,
    )
    _validate_holder_configuration(args)

    args.policy_epochs = 1
    with pytest.raises(ValueError, match="multi-epoch"):
        _validate_holder_configuration(args)
    args.policy_epochs = 4

    args.token_exact_coef = 1.0
    with pytest.raises(ValueError, match="isolate"):
        _validate_holder_configuration(args)
    args.token_exact_coef = 0.0

    args.holder_p_end = None
    with pytest.raises(ValueError, match="both"):
        _validate_holder_configuration(args)


def test_holder_two_stage_schedule_switches_from_discovery_to_consolidation() -> None:
    assert train_drm_rl_module._holder_exponent_for_step(
        start=2.0,
        end=0.0,
        step=25,
        total_steps=50,
        schedule="two_stage",
        switch_fraction=0.5,
    ) == pytest.approx(2.0)
    assert train_drm_rl_module._holder_exponent_for_step(
        start=2.0,
        end=0.0,
        step=26,
        total_steps=50,
        schedule="two_stage",
        switch_fraction=0.5,
    ) == pytest.approx(0.0)
    assert train_drm_rl_module._holder_exponent_for_step(
        start=2.0,
        end=0.0,
        step=50,
        total_steps=50,
        schedule="linear",
    ) == pytest.approx(0.0)


def test_holder_schedule_rejects_invalid_switch_fraction() -> None:
    with pytest.raises(ValueError, match="switch fraction"):
        train_drm_rl_module._holder_exponent_for_step(
            start=2.0,
            end=0.0,
            step=1,
            total_steps=50,
            schedule="two_stage",
            switch_fraction=1.0,
        )


def test_holder_two_stage_schedule_is_cli_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = [
        "train_drm_rl.py",
        "--source-config",
        "source.yaml",
        "--load-checkpoint",
        "source.pt",
        "--output-dir",
        "out",
    ]
    monkeypatch.setattr(sys, "argv", common)
    default = train_drm_rl_module.parse_args()
    assert default.holder_p_schedule == "linear"
    assert default.holder_p_switch_fraction == pytest.approx(0.5)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *common,
            "--holder-p-start",
            "2",
            "--holder-p-end",
            "0",
            "--holder-p-schedule",
            "two_stage",
            "--holder-p-switch-fraction",
            "0.6",
        ],
    )
    treatment = train_drm_rl_module.parse_args()
    assert treatment.holder_p_start == pytest.approx(2.0)
    assert treatment.holder_p_end == pytest.approx(0.0)
    assert treatment.holder_p_schedule == "two_stage"
    assert treatment.holder_p_switch_fraction == pytest.approx(0.6)


def test_apmpo_configuration_requires_isolated_multi_epoch_replay() -> None:
    args = SimpleNamespace(
        holder_p_start=None,
        holder_p_end=None,
        apmpo_gamma=0.8,
        apmpo_fac=False,
        apmpo_delta=1e-6,
        apmpo_clip_min=1e-4,
        apmpo_clip_max=4e-4,
        token_objective="reinforce",
        policy_epochs=4,
        tree_objective="none",
        reinforce_token_normalization="boundary_mean",
        lp_reg_coef=0.0,
        taco_coef=0.0,
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        rl_zvp_exact_coef=0.0,
        rldf_coef=0.0,
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        denoising_process_reward_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        lightning_nll_coef=0.0,
        latent_loop_credit_coef=0.0,
    )
    _validate_holder_configuration(args)

    args.holder_p_start = 0.0
    args.holder_p_end = 0.0
    with pytest.raises(ValueError, match="mutually exclusive"):
        _validate_holder_configuration(args)
    args.holder_p_start = None
    args.holder_p_end = None

    args.policy_epochs = 1
    with pytest.raises(ValueError, match="multi-epoch"):
        _validate_holder_configuration(args)
    args.policy_epochs = 4

    args.apmpo_gamma = None
    args.apmpo_fac = True
    with pytest.raises(ValueError, match="FAC"):
        _validate_holder_configuration(args)


def test_pmpo_configuration_requires_isolated_multi_epoch_replay() -> None:
    args = SimpleNamespace(
        holder_p_start=None,
        holder_p_end=None,
        apmpo_gamma=None,
        apmpo_fac=False,
        pmpo_ess_clip_threshold=0.1,
        pmpo_log_clip=0.4,
        pmpo_p_min=0.01,
        pmpo_p_max=0.99,
        pmpo_bisection_steps=10,
        token_objective="reinforce",
        policy_epochs=4,
        tree_objective="none",
        reinforce_token_normalization="boundary_mean",
        lp_reg_coef=0.0,
        taco_coef=0.0,
        pass_at_k_exact_coef=0.0,
        binary_sign_exact_coef=0.0,
        rl_zvp_exact_coef=0.0,
        rldf_coef=0.0,
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        continuous_time_rtg_coef=0.0,
        denoising_progress_coef=0.0,
        denoising_process_reward_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        critic_gae_coef=0.0,
        lightning_nll_coef=0.0,
        latent_loop_credit_coef=0.0,
    )
    _validate_holder_configuration(args)

    args.apmpo_gamma = 0.8
    with pytest.raises(ValueError, match="mutually exclusive"):
        _validate_holder_configuration(args)
    args.apmpo_gamma = None

    args.holder_p_start = 0.0
    args.holder_p_end = 0.0
    with pytest.raises(ValueError, match="mutually exclusive"):
        _validate_holder_configuration(args)
    args.holder_p_start = None
    args.holder_p_end = None

    args.policy_epochs = 1
    with pytest.raises(ValueError, match="multi-epoch"):
        _validate_holder_configuration(args)
    args.policy_epochs = 4

    args.pmpo_p_max = 4.1
    with pytest.raises(ValueError, match="exponent bounds"):
        _validate_holder_configuration(args)


def test_pmpo_cli_defaults_match_paper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_drm_rl.py",
            "--source-config",
            "source.yaml",
            "--load-checkpoint",
            "source.pt",
            "--output-dir",
            "out",
            "--pmpo-ess-clip-threshold",
            "0.1",
        ],
    )
    args = train_drm_rl_module.parse_args()
    assert args.pmpo_ess_clip_threshold == pytest.approx(0.1)
    assert args.pmpo_log_clip == pytest.approx(0.4)
    assert args.pmpo_p_min == pytest.approx(0.01)
    assert args.pmpo_p_max == pytest.approx(0.99)
    assert args.pmpo_bisection_steps == 10


def test_global_token_action_normalization_algorithm_name_is_explicit() -> None:
    args = SimpleNamespace(
        pass_at_k_exact_coef=0.0,
        pass_at_k=1,
        binary_sign_exact_coef=0.0,
        lightning_decoupled_rewards=False,
        view_credit_mode="generalized",
        augmentation_view_mode="full",
        tree_objective="none",
        token_exact_coef=0.0,
        row_exact_coef=0.0,
        critic_gae_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        fixed_state_step_coef=0.0,
        token_objective="reinforce",
        continuous_time_rtg_coef=0.0,
        reinforce_token_normalization="global_action_mean",
        policy_epochs=1,
    )
    assert _algorithm_name(args) == (
        "DiPO-inspired globally token-action-normalized REINFORCE"
    )


def test_pairwise_dpo_replay_starts_at_log_two_and_backpropagates() -> None:
    model = _ReplayDRM()
    batch = {
        "inputs": torch.zeros(2, 4, dtype=torch.long),
        "labels": torch.zeros(2, 4, dtype=torch.long),
    }
    state = RecurrentState(
        decode_latent=torch.zeros(2, 5, 1),
        scratchpad_latent=torch.zeros(2, 5, 1),
        outer_timestep=torch.ones(2),
        mask_fraction=torch.ones(2),
    )
    with torch.no_grad():
        logits = model.core.logits.expand(2, -1, -1)
        actions = sample_actions(
            logits,
            keep_count=2,
            mask_token_id=4,
            token_temperature=1.0,
            position_temperature=1.0,
            generator=torch.Generator().manual_seed(37),
        )
    record = _snapshot_boundary(
        step_index=0,
        timestep=8,
        state=state,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=2,
    )
    result = RolloutResult(
        records=[record],
        predictions=actions.tokens,
        rewards=torch.tensor([2.0, 1.0]),
        advantages=torch.tensor([1.0, -1.0]),
        token_exact_advantages=None,
        trajectory_delta_advantages=None,
        trajectory_delta_active_groups=None,
        denoising_progress_weights=None,
        stepwise_advantages=None,
        stepwise_active_groups=None,
        critic_gae_advantages=None,
        critic_gae_active_groups=None,
        active_groups=torch.tensor([True]),
        reward_metrics={},
        rollout_token_log_prob=actions.token_log_prob[:, None],
        rollout_position_log_prob=actions.position_log_prob[:, None],
        rollout_entropy=actions.token_entropy[:, None],
    )

    metrics = _policy_backward(
        model,
        batch,
        result,
        token_objective="pairwise_dpo",
        gdsd_psi=0.5,
        token_temperature=1.0,
        position_temperature=1.0,
        position_coef=0.0,
        entropy_coef=0.0,
        token_exact_coef=0.0,
        trajectory_delta_coef=0.0,
        denoising_progress_coef=0.0,
        stepwise_advantage_coef=0.0,
        group_size=2,
        dpo_beta=0.1,
    )

    assert metrics["dpo_loss"] == pytest.approx(math.log(2.0))
    assert metrics["dpo_pair_margin"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["dpo_reward_gap"] == pytest.approx(1.0)
    assert metrics["dpo_pair_count"] == pytest.approx(1.0)
    assert metrics["dpo_active_group_fraction"] == pytest.approx(1.0)
    assert model.core.logits.grad is not None
    assert torch.isfinite(model.core.logits.grad).all()
    assert model.core.logits.grad.norm() > 0


def test_rollout_rejects_unknown_boundary_selection() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    with pytest.raises(ValueError, match="unknown gradient boundary selection"):
        generate_rollouts(
            model,
            prompt_batch,
            group_size=2,
            token_temperature=1.0,
            position_temperature=1.0,
            gradient_boundaries=1,
            gradient_boundary_selection="not-a-policy",
            generator=torch.Generator().manual_seed(23),
        )


def test_rollout_retains_only_requested_half_window_boundaries() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    early = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        gradient_boundary_selection="early_half",
        generator=torch.Generator().manual_seed(23),
    )[1]
    late = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=2,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=2,
        gradient_boundary_selection="late_half",
        generator=torch.Generator().manual_seed(23),
    )[1]

    assert [record.step_index for record in early] == [0]
    assert [record.step_index for record in late] == [1, 2]


def test_random_boundary_indices_are_reproducible_unique_and_uniform() -> None:
    first = torch.Generator().manual_seed(8801)
    second = torch.Generator().manual_seed(8801)
    draws_a = [
        _random_boundary_indices(9, 3, generator=first)
        for _ in range(4_000)
    ]
    draws_b = [
        _random_boundary_indices(9, 3, generator=second)
        for _ in range(4_000)
    ]

    assert draws_a == draws_b
    assert all(len(draw) == 3 for draw in draws_a)
    assert all(draw <= set(range(1, 9)) for draw in draws_a)
    counts = torch.tensor(
        [sum(index in draw for draw in draws_a) for index in range(1, 9)]
    )
    # Every eligible boundary has inclusion probability requested/population.
    expected = len(draws_a) * 3 / 8
    assert torch.all((counts - expected).abs() < 120)


def test_half_window_boundaries_match_video_rlvr_first_half_and_control() -> None:
    assert _half_window_boundary_indices(16, 4, early=True) == {0, 2, 5, 7}
    assert _half_window_boundary_indices(16, 4, early=False) == {8, 10, 13, 15}
    assert _half_window_boundary_indices(16, 8, early=True) == set(range(8))
    assert _half_window_boundary_indices(16, 8, early=False) == set(range(8, 16))


def test_half_window_boundaries_handle_odd_and_degenerate_horizons() -> None:
    assert _half_window_boundary_indices(9, 9, early=True) == {0, 1, 2, 3}
    assert _half_window_boundary_indices(9, 9, early=False) == {4, 5, 6, 7, 8}
    assert _half_window_boundary_indices(1, 4, early=True) == {0}
    assert _half_window_boundary_indices(1, 4, early=False) == {0}


def test_all_action_random_boundaries_include_initial_uniformly() -> None:
    generator = torch.Generator().manual_seed(260714522)
    draws = [
        _random_boundary_indices(
            9,
            3,
            generator=generator,
            include_initial=True,
        )
        for _ in range(4_000)
    ]
    assert all(len(draw) == 3 for draw in draws)
    assert all(draw <= set(range(9)) for draw in draws)
    counts = torch.tensor(
        [sum(index in draw for draw in draws) for index in range(9)]
    )
    expected = len(draws) * 3 / 9
    assert torch.all((counts - expected).abs() < 120)
    assert counts[0] > 0


def test_stratified_boundaries_are_reproducible_unique_and_unbiased() -> None:
    first = torch.Generator().manual_seed(251004019)
    second = torch.Generator().manual_seed(251004019)
    draws_a = [
        _stratified_boundary_indices(16, 4, generator=first)
        for _ in range(4_000)
    ]
    draws_b = [
        _stratified_boundary_indices(16, 4, generator=second)
        for _ in range(4_000)
    ]

    assert draws_a == draws_b
    assert all(len(draw) == 4 for draw in draws_a)
    assert all(draw <= set(range(16)) for draw in draws_a)
    assert all(
        sum(index in draw for index in range(start, start + 4)) == 1
        for draw in draws_a
        for start in range(0, 16, 4)
    )
    counts = torch.tensor(
        [sum(index in draw for draw in draws_a) for index in range(16)]
    )
    expected = len(draws_a) / 4
    assert torch.all((counts - expected).abs() < 100)


def test_stratified_boundaries_fail_closed_for_unequal_integer_strata() -> None:
    with pytest.raises(ValueError, match="horizon.*divisible"):
        _stratified_boundary_indices(
            15,
            4,
            generator=torch.Generator().manual_seed(1),
        )


def test_random_boundary_selection_requires_dedicated_generator() -> None:
    model = _ClockRecordingDRM()
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }

    with pytest.raises(ValueError, match="requires a dedicated generator"):
        generate_rollouts(
            model,
            prompt_batch,
            group_size=2,
            token_temperature=1.0,
            position_temperature=1.0,
            gradient_boundaries=1,
            gradient_boundary_selection="random_uniform",
            generator=torch.Generator().manual_seed(23),
        )


def test_random_boundary_rng_does_not_change_rollout_sampling() -> None:
    prompt_batch = {
        "inputs": torch.zeros(1, 4, dtype=torch.long),
        "labels": torch.zeros(1, 4, dtype=torch.long),
    }
    first = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        gradient_boundary_selection="random_uniform",
        boundary_generator=torch.Generator().manual_seed(1),
        generator=torch.Generator().manual_seed(71),
    )
    second = generate_rollouts(
        _ClockRecordingDRM(),
        prompt_batch,
        group_size=4,
        token_temperature=1.0,
        position_temperature=1.0,
        gradient_boundaries=1,
        gradient_boundary_selection="random_uniform",
        boundary_generator=torch.Generator().manual_seed(3),
        generator=torch.Generator().manual_seed(71),
    )

    assert [record.step_index for record in first[1]] != [
        record.step_index for record in second[1]
    ]
    torch.testing.assert_close(first[2], second[2])
    torch.testing.assert_close(first[3], second[3])
    torch.testing.assert_close(first[4], second[4])


def test_dga_launcher_is_compute_matched_and_serialized() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_dga_rl.sh"
    ).read_text(encoding="utf-8")

    assert "ARMS=(energy raw_reward)" in launcher
    assert '--dga-weight-source "$arm"' in launcher
    assert launcher.count("--dga-mask-samples 3") == 2
    assert launcher.count("--dga-kl-coef 0.01") == 2
    assert launcher.count("--sft-coef 0.25") == 2
    assert 'MILESTONES=(25 50 75 100 125 150 175 200)' in launcher
    assert "CONTINUOUS_TIME_RTG_RL_COMPLETE" in launcher
    assert "CONTINUOUS_TIME_RTG_SKIPPED" in launcher
    assert "training_metrics.jsonl" in launcher
    assert "tail_mean_ess" in launcher
    assert "tail_pair_weighted_ranking_accuracy" in launcher
    assert "energy_ess_exceeds_raw_reward" in launcher
    assert "energy_ranking_above_chance" in launcher


def test_udm_dipod_launcher_is_matched_and_serialized_after_scheduler() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    wrapper = (scripts / "run_gh200_w2048_udm_dipod_rl.sh").read_text(
        encoding="utf-8"
    )
    generic = (scripts / "run_gh200_w2048_udm_grpo_rl.sh").read_text(
        encoding="utf-8"
    )

    assert "REVOCABLE_SCHEDULER_RL_COMPLETE" in wrapper
    assert "DRM_ON_POLICY_ELBO_COEF:-0.05" in wrapper
    assert "DRM_ON_POLICY_ELBO_MASK_SAMPLES:-3" in wrapper
    assert "DRM_ON_POLICY_ELBO_TIMESTEP_REGION:-uniform" in wrapper
    assert "UDM_DIPOD_RL_COMPLETE" in wrapper
    assert '--on-policy-elbo-coef "$DIPOD_COEF"' in generic
    assert '--on-policy-elbo-mask-samples "$DIPOD_MASK_SAMPLES"' in generic
    assert '--on-policy-elbo-timestep-region "$DIPOD_TIMESTEP_REGION"' in generic
    assert "udm_grpo_winner" in generic
    assert 'touch "$RUN_ROOT/$COMPLETE_MARKER"' in generic


def test_udm_dipod_quadrature_launcher_changes_only_elbo_time_estimator() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    wrapper = (
        scripts / "run_gh200_w2048_udm_dipod_quadrature_rl.sh"
    ).read_text(encoding="utf-8")
    monitor = (
        scripts / "monitor_w2048_udm_dipod_quadrature_queue.sh"
    ).read_text(encoding="utf-8")

    assert "UDM_DIPOD_RL_COMPLETE" in wrapper
    assert "DRM_ON_POLICY_ELBO_COEF:-0.05" in wrapper
    assert "DRM_ON_POLICY_ELBO_MASK_SAMPLES:-3" in wrapper
    assert (
        "DRM_ON_POLICY_ELBO_TIMESTEP_REGION:-quadrature_uniform" in wrapper
    )
    assert "udm_grpo_dipod_beta005_gl3" in wrapper
    assert "UDM_DIPOD_QUADRATURE_RL_COMPLETE" in wrapper
    assert "run_gh200_w2048_udm_grpo_rl.sh" in wrapper
    assert 'test "$control_trainer_sha" = "$treatment_trainer_sha"' in wrapper
    assert "on_policy_elbo_timestep_region=uniform" in wrapper
    assert "UDM_DIPOD_QUADRATURE_RL_COMPLETE" in monitor
    assert "run_gh200_w2048_udm_dipod_quadrature_rl.sh" in monitor
