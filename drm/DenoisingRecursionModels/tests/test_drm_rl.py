import math

import numpy as np
import pytest
import torch

from evaluators.arc import _crop
from models.losses import IGNORE_LABEL_ID

from models.drm_rl import (
    arc_candidate_consensus_utility,
    BackplayArcStates,
    BernoulliSchedulerActions,
    PathStateCritic,
    PrismQualityHead,
    RevocableSchedulerHead,
    TerminalEnergyHead,
    TrajectoryFlowNormalizer,
    XFlowStepPolicy,
    action_log_probs,
    antithetic_completion_masks,
    apply_position_action,
    arc_verifier_reward,
    blend_terminal_and_critic_policy_loss,
    bacd_commit_mask,
    categorical_temporal_consistency_loss,
    centralized_sequence_score_from_log_probs,
    connected_component_confidence_seeds,
    clipped_self_normalized_energy_weights,
    completion_action_log_prob_from_log_probs,
    rldf_clipped_completion_log_prob_from_log_probs,
    continuous_time_group_reward_to_go,
    credit_conserving_boundary_cell_coefficients,
    cyclic_support_output_negative_condition,
    core_logits,
    correct_trajectory_token_nll,
    critic_gae_advantages,
    decoupled_group_reward_advantages,
    denoising_process_reward_advantages,
    discriminative_token_credit_weights,
    distribution_guided_token_credit_weights,
    guidance_contrastive_token_credit_weights,
    monte_carlo_pass_k_advantages,
    pass_k_monte_carlo_calibration_loss,
    denoising_progress_weights,
    denoising_order_confidence_diagnostics,
    discrete_diffusion_dpo_loss,
    discrete_tilt_matching_loss,
    dopsd_future_teacher_targets,
    dopsd_generalized_jsd_loss,
    topd_trace_aligned_reverse_kl_loss,
    topd_trace_aligned_score_function_loss,
    fixed_state_action_log_probs_from_log_probs,
    fixed_state_branch_advantages,
    gspo_clipped_surrogate,
    truncated_importance_surrogate,
    holder_clipped_surrogate,
    gdsd_tlc_regression_loss,
    greedy_boundary_completion,
    group_pairwise_dpo_loss,
    group_centered_rewards,
    group_relative_advantages,
    grouped_credit_coefficient_rank_metrics,
    globally_normalized_token_policy_loss,
    masked_selected_action_policy_loss,
    hindsight_aware_token_advantages,
    inject_backplay_arc_artifacts,
    latent_action_log_probs,
    latent_loop_action_log_prob,
    linear_auxiliary_anneal_scale,
    local_global_advantage_alignment,
    latent_action_log_probs_from_log_probs,
    sum_latent_action_trajectory_log_probs,
    low_probability_regularization_loss,
    taco_calibrated_token_policy_loss,
    taco_tail_credit_diagnostics,
    load_xflow_step_policy_checkpoint,
    load_prism_quality_head_checkpoint,
    load_revocable_scheduler_checkpoint,
    monotonic_fixed_cardinality_commit_mask,
    normalize_terminal_gae_scale,
    nonempty_bernoulli_scheduler_log_prob,
    on_policy_trajectory_matching_loss,
    generalized_view_advantages,
    plackett_luce_log_prob,
    partial_grid_potential,
    pass_at_k_grpo_advantages,
    binary_sign_advantages,
    rl_zvp_token_advantages,
    path_state_features,
    path_state_feature_pool_bank,
    remedi_confidence_bce_loss,
    remedi_confidence_targets,
    repeat_batch,
    revocable_scheduler_features,
    relative_score_policy_loss,
    retained_latent_cosine_progress,
    row_exact_view_group_advantages,
    self_conditioned_kl_credit_weights,
    sample_actions,
    sampled_boundary_completion,
    sample_backplay_arc_states,
    sample_remedi_arc_corruption,
    sample_raster_actions,
    sample_scheduler_actions,
    sample_nonempty_bernoulli_scheduler_actions,
    sample_fixed_state_branch_completions,
    scheduler_position_log_prob,
    self_reset_boundary_scores,
    sandwiched_policy_gradient_loss,
    self_rewarding_smc_final_particle,
    self_rewarding_smc_resample_step,
    soar_commit_branches,
    soar_prune_beam_candidates,
    tau_budget_commit_mask,
    entropy_budget_commit_mask,
    espo_clipped_sequence_loss,
    espo_sequence_elbo_scores,
    signed_advantage_masked_diffusion_loss,
    stability_weighted_scores,
    spatial_frontier_keep_mask,
    time_annealed_conditioning_perturbation,
    softmax_trajectory_matching_advantages,
    stepwise_effective_rewards,
    joint_stepwise_group_advantages,
    turning_point_stepwise_rewards,
    strict_pairwise_energy_ranking_loss,
    token_exact_group_advantages,
    tree_bottom_up_advantages,
    tree_descendant_means,
    tree_positive_advantage_distillation_loss,
    transform_augmented_group_advantages,
    trajectory_potential_differences,
    trajectory_flow_balance_loss,
    weighted_masked_diffusion_alignment_loss,
    gempo_weighted_log_likelihood_loss,
    wd1_weighted_log_likelihood_loss,
    x_prediction_alignment_loss,
    x_prediction_flow_step,
    xflow_clipped_policy_loss,
    xflow_logscale_step_fraction,
    xflow_policy_features,
    xflow_token_group_advantages,
)


def test_factor_boundary_cell_allocation_conserves_credit_and_sign() -> None:
    credits = torch.tensor([[2.0, -3.0], [0.5, 0.0]], requires_grad=True)
    scores = torch.tensor(
        [
            [[4.0, 1.0, -2.0, 0.0], [0.0, 3.0, 1.0, -1.0]],
            [[-3.0, 0.0, 2.0, 5.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        requires_grad=True,
    )
    valid = torch.tensor(
        [
            [[True, True, True, False], [True, True, False, False]],
            [[True, True, True, True], [False, False, False, False]],
        ]
    )

    coefficients, metrics = credit_conserving_boundary_cell_coefficients(
        credits,
        scores,
        valid,
        temperature=0.5,
        concentration=0.7,
    )

    for batch, boundary in ((0, 0), (0, 1), (1, 0)):
        torch.testing.assert_close(
            coefficients[batch, boundary, valid[batch, boundary]].mean(),
            credits.detach()[batch, boundary],
        )
    assert coefficients[~valid].abs().sum() == 0
    assert (coefficients[0, 0, valid[0, 0]] >= 0).all()
    assert (coefficients[0, 1, valid[0, 1]] <= 0).all()
    assert not coefficients.requires_grad
    assert metrics["factor_boundary_credit_mean_error"] < 1e-6
    assert metrics["factor_sign_flip_fraction"] == 0
    assert 0 < metrics["factor_allocation_ess_fraction"] <= 1


def test_factor_uniform_control_is_cell_count_invariant() -> None:
    credits = torch.tensor([[1.5, -0.75]])
    scores = torch.randn(1, 2, 5)
    valid = torch.tensor(
        [[[True, True, False, False, False], [True, True, True, True, True]]]
    )
    coefficients, metrics = credit_conserving_boundary_cell_coefficients(
        credits,
        scores,
        valid,
        concentration=0.0,
    )
    torch.testing.assert_close(coefficients[0, 0, :2], torch.full((2,), 1.5))
    torch.testing.assert_close(coefficients[0, 1], torch.full((5,), -0.75))
    assert metrics["factor_allocation_ess_fraction"] == pytest.approx(1.0)
    assert metrics["factor_allocation_normalized_entropy"] == pytest.approx(1.0)


def test_factor_boundary_cell_allocation_fails_closed_on_invalid_credit() -> None:
    credits = torch.tensor([[1.0]])
    scores = torch.zeros(1, 1, 2)
    empty = torch.zeros_like(scores, dtype=torch.bool)
    with pytest.raises(ValueError, match="nonzero boundary credit"):
        credit_conserving_boundary_cell_coefficients(credits, scores, empty)
    with pytest.raises(ValueError, match="temperature"):
        credit_conserving_boundary_cell_coefficients(
            torch.zeros_like(credits), scores, empty, temperature=0
        )
    with pytest.raises(ValueError, match="concentration"):
        credit_conserving_boundary_cell_coefficients(
            torch.zeros_like(credits), scores, empty, concentration=1.1
        )


def test_spatial_frontier_component_seeds_are_d4_equivariant() -> None:
    eligible_grid = torch.tensor(
        [[
            [1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ]],
        dtype=torch.bool,
    )
    confidence_grid = torch.tensor(
        [[
            [0.2, 0.9, 0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.7, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.7],
        ]]
    )
    seeds = connected_component_confidence_seeds(
        confidence_grid.flatten(1), eligible_grid.flatten(1), grid_size=5
    ).reshape_as(eligible_grid)
    assert seeds.sum() == 3
    assert seeds[0, 0, 1] and seeds[0, 3, 3] and seeds[0, 4, 4]

    rotated_eligible = torch.rot90(eligible_grid, 1, dims=(-2, -1))
    rotated_confidence = torch.rot90(confidence_grid, 1, dims=(-2, -1))
    rotated_seeds = connected_component_confidence_seeds(
        rotated_confidence.flatten(1),
        rotated_eligible.flatten(1),
        grid_size=5,
    ).reshape_as(rotated_eligible)
    assert torch.equal(rotated_seeds, torch.rot90(seeds, 1, dims=(-2, -1)))


def test_spatial_frontier_keep_mask_commutes_with_rotation() -> None:
    confidence_grid = torch.arange(25, dtype=torch.float32).reshape(1, 5, 5) / 25
    eligible_grid = torch.ones_like(confidence_grid, dtype=torch.bool)
    committed_grid = torch.zeros_like(eligible_grid)
    committed_grid[:, 2, 2] = True
    seed_grid = committed_grid.clone()
    keep, radius = spatial_frontier_keep_mask(
        confidence_grid.flatten(1),
        eligible_grid.flatten(1),
        committed_grid.flatten(1),
        seed_grid.flatten(1),
        torch.tensor([5]),
        grid_size=5,
    )
    assert keep.sum() == 5 and radius.item() == 1

    rotated = tuple(
        torch.rot90(grid, 1, dims=(-2, -1)).flatten(1)
        for grid in (
            confidence_grid,
            eligible_grid,
            committed_grid,
            seed_grid,
        )
    )
    rotated_keep, rotated_radius = spatial_frontier_keep_mask(
        *rotated,
        torch.tensor([5]),
        grid_size=5,
    )
    assert torch.equal(
        rotated_keep.reshape(1, 5, 5),
        torch.rot90(keep.reshape(1, 5, 5), 1, dims=(-2, -1)),
    )
    assert torch.equal(rotated_radius, radius)


def test_latent_loop_action_log_prob_weights_every_recurrence() -> None:
    intermediate = torch.zeros(2, 2, 3, 4, requires_grad=True)
    final = torch.zeros(2, 3, 4, requires_grad=True)
    tokens = torch.tensor([[0, 1, 2], [2, 1, 0]])
    order = torch.tensor([[0, 2, 1], [2, 0, 1]])

    scores, metrics = latent_loop_action_log_prob(
        intermediate,
        final,
        tokens,
        order,
        keep_count=2,
        mask_token_id=3,
        temperature=1.0,
        weighting="progressive",
        progressive_alpha=1.0,
    )

    torch.testing.assert_close(
        metrics["latent_loop_weights"], torch.tensor([1 / 6, 2 / 6, 3 / 6])
    )
    assert metrics["latent_loop_count"] == 3
    assert metrics["latent_loop_terminal_weight"] == pytest.approx(0.5)
    torch.testing.assert_close(scores, torch.full((2,), -math.log(3.0)))
    scores.sum().backward()
    assert intermediate.grad is not None
    assert final.grad is not None
    assert bool((intermediate.grad.abs().sum(dim=(0, 2, 3)) > 0).all())
    final_gradient_by_token = final.grad.abs().sum(dim=(0, 1))
    assert bool((final_gradient_by_token[:3] > 0).all())
    assert final_gradient_by_token[3] == 0


def test_lp_reg_protects_only_low_probability_nonoise_negative_action() -> None:
    probabilities = torch.tensor(
        [
            [[0.800, 0.150, 0.049, 0.001], [0.800, 0.150, 0.049, 0.001]],
            [[0.800, 0.150, 0.049, 0.001], [0.800, 0.150, 0.049, 0.001]],
        ],
        dtype=torch.float32,
    )
    log_probs = probabilities.log().requires_grad_()
    sampled = torch.tensor([[2, 0], [1, 1]])
    selected = torch.ones(2, 2, dtype=torch.bool)

    loss, metrics = low_probability_regularization_loss(
        log_probs,
        sampled,
        selected,
        torch.tensor([-1.0, 1.0]),
        percentile=0.5,
        min_p_ratio=0.02,
    )
    loss.backward()

    assert loss > 0
    assert metrics["lp_reg_negative_action_fraction"] == pytest.approx(0.5)
    assert metrics["lp_reg_tail_action_fraction"] == pytest.approx(0.25)
    assert metrics["lp_reg_active_action_fraction"] == pytest.approx(0.25)
    assert metrics["lp_reg_noise_filtered_tail_fraction"] == pytest.approx(0.0)
    assert log_probs.grad is not None
    assert log_probs.grad[0, 0].abs().sum() > 0
    assert log_probs.grad[0, 1].abs().sum() == 0
    assert log_probs.grad[1].abs().sum() == 0


def test_lp_reg_computes_tail_before_intersecting_negative_samples() -> None:
    sampled_probabilities = torch.tensor(
        [[0.20, 0.30, 0.40, 0.50], [0.01, 0.02, 0.80, 0.90]],
        dtype=torch.float32,
    )
    probabilities = torch.stack(
        (sampled_probabilities, 1.0 - sampled_probabilities), dim=-1
    )
    loss, metrics = low_probability_regularization_loss(
        probabilities.log().requires_grad_(),
        torch.zeros(2, 4, dtype=torch.long),
        torch.ones(2, 4, dtype=torch.bool),
        torch.tensor([-1.0, 1.0]),
        percentile=0.25,
        min_p_ratio=0.02,
    )

    # The two globally lowest-probability actions belong to the positive row,
    # so neither can activate Lp-Reg.  Computing the percentile within the
    # negative row instead would incorrectly protect its 0.20 action.
    assert loss == 0
    assert metrics["lp_reg_tail_action_fraction"] == pytest.approx(0.25)
    assert metrics["lp_reg_active_action_fraction"] == 0
    assert metrics["lp_reg_active_negative_fraction"] == 0


def test_lp_reg_filters_extremely_low_probability_noise_action() -> None:
    probabilities = torch.tensor(
        [[[0.800, 0.150, 0.049, 0.001], [0.800, 0.150, 0.049, 0.001]]],
        dtype=torch.float32,
    )
    log_probs = probabilities.log().requires_grad_()
    loss, metrics = low_probability_regularization_loss(
        log_probs,
        torch.tensor([[3, 0]]),
        torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([-1.0]),
        percentile=0.5,
        min_p_ratio=0.02,
    )

    assert loss == 0
    assert metrics["lp_reg_active_action_fraction"] == 0
    assert metrics["lp_reg_noise_filtered_tail_fraction"] == 1


def test_taco_diagnostic_isolates_positive_implausible_tail_actions() -> None:
    probabilities = torch.tensor(
        [
            [[0.990, 0.009, 0.001]],
            [[0.990, 0.009, 0.001]],
            [[0.990, 0.009, 0.001]],
        ],
        dtype=torch.float32,
    )
    metrics = taco_tail_credit_diagnostics(
        probabilities.log(),
        torch.tensor([[2], [0], [2]]),
        torch.ones(3, 1, dtype=torch.bool),
        torch.tensor([1.0, 1.0, -1.0]),
    )

    assert metrics["taco_positive_action_fraction"] == pytest.approx(2 / 3)
    assert metrics["taco_risky_selected_action_fraction"] == pytest.approx(1 / 3)
    assert metrics["taco_risky_positive_action_fraction"] == pytest.approx(0.5)
    assert metrics["taco_positive_advantage_mass_risky_fraction"] == pytest.approx(
        0.5
    )
    assert 0.1 < metrics["taco_minimum_weight"] < 0.3
    assert metrics["taco_risky_sample_probability_mean"] == pytest.approx(0.001)


def test_taco_diagnostic_rejects_invalid_risk_parameters() -> None:
    with pytest.raises(ValueError, match="alpha"):
        taco_tail_credit_diagnostics(
            torch.tensor([[[0.5, 0.5]]]).log(),
            torch.tensor([[0]]),
            torch.ones(1, 1, dtype=torch.bool),
            torch.tensor([1.0]),
            alpha=1.0,
        )


def test_taco_policy_loss_calibrates_positive_tail_but_not_negative_tail() -> None:
    probabilities = torch.tensor(
        [
            [[0.990, 0.009, 0.001]],
            [[0.990, 0.009, 0.001]],
            [[0.990, 0.009, 0.001]],
        ],
        dtype=torch.float32,
    )
    log_probs = probabilities.log().detach().requires_grad_(True)
    loss, metrics = taco_calibrated_token_policy_loss(
        log_probs,
        torch.tensor([[2], [0], [2]]),
        torch.ones(3, 1, dtype=torch.bool),
        torch.tensor([1.0, 1.0, -1.0]),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert metrics["taco_policy_loss"] == pytest.approx(float(loss.detach()))
    positive_tail_gradient = abs(float(log_probs.grad[0, 0, 2]))
    negative_tail_gradient = abs(float(log_probs.grad[2, 0, 2]))
    entropy = -float((probabilities[0, 0] * probabilities[0, 0].log()).sum())
    risk = -math.log(0.001) - entropy + math.log(0.01)
    expected_weight = 1.0 - 0.9 * (1.0 - math.exp(-risk))
    assert positive_tail_gradient / negative_tail_gradient == pytest.approx(
        expected_weight
    )
    assert metrics["taco_minimum_weight"] == pytest.approx(expected_weight)
    assert negative_tail_gradient == pytest.approx(1 / 3)


def test_denoising_process_reward_only_refines_positive_outcomes() -> None:
    outcome = torch.tensor([1.0, -1.0, 0.5, -0.5])
    base_exact = torch.tensor([1.0, 0.0, 1.0, 0.0])
    suffix_exact = torch.tensor(
        [
            [1.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ]
    )

    total, active, metrics = denoising_process_reward_advantages(
        outcome,
        base_exact,
        suffix_exact,
        group_size=2,
        coefficient=1.0,
    )

    # Both groups have 50% full-rollout success. Only positive outcome
    # advantages receive suffix-derived refinement.
    torch.testing.assert_close(
        metrics["dpr_process_reward"],
        torch.tensor([0.5, -0.5, -0.5, 0.5]),
    )
    torch.testing.assert_close(total, torch.tensor([1.5, -1.0, 0.0, -0.5]))
    assert active.tolist() == [True, True]
    assert metrics["dpr_positive_outcome"].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_denoising_process_reward_uses_exact_gate_not_shaped_advantage() -> None:
    # The wrong rollout deliberately has the largest shaped ARC advantage.
    # DPR Equation 6 is correctness-gated, so only the exact rollout may
    # receive suffix-derived credit.
    shaped = torch.tensor([-0.25, 2.0])
    base_exact = torch.tensor([1.0, 0.0])
    suffix_exact = torch.tensor([[1.0, 1.0], [1.0, 1.0]])

    total, _, metrics = denoising_process_reward_advantages(
        shaped,
        base_exact,
        suffix_exact,
        group_size=2,
        coefficient=1.0,
    )

    torch.testing.assert_close(
        metrics["dpr_exact_outcome_advantage"], torch.tensor([0.5, -0.5])
    )
    assert metrics["dpr_positive_outcome"].tolist() == [1.0, 0.0]
    torch.testing.assert_close(
        metrics["dpr_gated_process_reward"], torch.tensor([0.5, 0.0])
    )
    torch.testing.assert_close(total, torch.tensor([0.25, 2.0]))


def test_denoising_process_reward_validates_suffix_groups() -> None:
    with pytest.raises(ValueError, match="multiple suffix branches"):
        denoising_process_reward_advantages(
            torch.tensor([1.0, -1.0]),
            torch.tensor([1.0, 0.0]),
            torch.tensor([[1.0], [0.0]]),
            group_size=2,
        )


def test_credit_coefficient_rank_identifies_scalar_advantage_collapse() -> None:
    coefficients = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [-2.0, -2.0, -2.0, -2.0],
            [0.5, 0.5, 0.5, 0.5],
            [-1.0, -1.0, -1.0, -1.0],
        ]
    )
    metrics = grouped_credit_coefficient_rank_metrics(
        coefficients,
        torch.ones_like(coefficients, dtype=torch.bool),
        group_size=4,
    )

    assert metrics["effective_rank"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["stable_rank"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["energy_outside_top2"] == pytest.approx(0.0)
    assert metrics["active_action_fraction"] == pytest.approx(1.0)
    assert metrics["nonzero_group_fraction"] == pytest.approx(1.0)


def test_credit_coefficient_rank_detects_four_independent_action_patterns() -> None:
    coefficients = torch.eye(4)
    metrics = grouped_credit_coefficient_rank_metrics(
        coefficients,
        torch.ones_like(coefficients, dtype=torch.bool),
        group_size=4,
    )

    assert metrics["effective_rank"] == pytest.approx(4.0, abs=1e-5)
    assert metrics["stable_rank"] == pytest.approx(4.0, abs=1e-5)
    assert metrics["energy_outside_top2"] == pytest.approx(0.5, abs=1e-5)
    assert metrics["active_action_fraction"] == pytest.approx(0.25)


def test_credit_coefficient_rank_masks_padding_and_reports_zero_groups() -> None:
    coefficients = torch.tensor(
        [
            [1.0, 8.0, 0.0],
            [-1.0, 7.0, 0.0],
            [0.0, 6.0, 0.0],
            [0.0, 5.0, 0.0],
        ]
    )
    valid = torch.tensor(
        [
            [True, False, False],
            [True, False, False],
            [True, False, False],
            [True, False, False],
        ]
    )
    metrics = grouped_credit_coefficient_rank_metrics(
        coefficients,
        valid,
        group_size=2,
    )

    assert metrics["effective_rank"] == pytest.approx(0.5, abs=1e-5)
    assert metrics["nonzero_group_fraction"] == pytest.approx(0.5)
    assert metrics["active_action_fraction"] == pytest.approx(0.5)
    assert metrics["valid_action_fraction"] == pytest.approx(1 / 3)


def test_credit_coefficient_rank_rejects_invalid_layout() -> None:
    with pytest.raises(ValueError, match="complete groups"):
        grouped_credit_coefficient_rank_metrics(
            torch.ones(3, 2),
            torch.ones(3, 2, dtype=torch.bool),
            group_size=2,
        )
    with pytest.raises(ValueError, match="boolean"):
        grouped_credit_coefficient_rank_metrics(
            torch.ones(2, 2),
            torch.ones(2, 2),
            group_size=2,
        )


def test_global_token_policy_loss_is_invariant_to_boundary_partition() -> None:
    advantages = torch.tensor([1.5, -0.5])
    early = torch.tensor(
        [[-0.2, -0.7], [-1.1, -0.4]],
        requires_grad=True,
    )
    late = torch.tensor([[-0.3], [-1.4]], requires_grad=True)
    total_action_count = early.numel() + late.numel()

    partitioned = globally_normalized_token_policy_loss(
        early,
        advantages,
        total_action_count=total_action_count,
    ) + globally_normalized_token_policy_loss(
        late,
        advantages,
        total_action_count=total_action_count,
    )
    concatenated = globally_normalized_token_policy_loss(
        torch.cat((early, late), dim=1),
        advantages,
        total_action_count=total_action_count,
    )

    torch.testing.assert_close(partitioned, concatenated)
    partitioned.backward()
    torch.testing.assert_close(
        early.grad,
        -advantages[:, None].expand_as(early) / total_action_count,
    )
    torch.testing.assert_close(
        late.grad,
        -advantages[:, None].expand_as(late) / total_action_count,
    )


@pytest.mark.parametrize(
    ("selected", "advantages", "total_action_count", "message"),
    [
        (torch.zeros(2), torch.zeros(2), 2, "shape"),
        (torch.zeros(2, 1), torch.zeros(2, 1), 2, "advantages"),
        (torch.zeros(2, 1), torch.zeros(3), 2, "disagree"),
        (torch.zeros(2, 1), torch.zeros(2), 0, "positive"),
        (torch.zeros(2, 2), torch.zeros(2), 3, "exceed"),
    ],
)
def test_global_token_policy_loss_rejects_invalid_inputs(
    selected: torch.Tensor,
    advantages: torch.Tensor,
    total_action_count: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        globally_normalized_token_policy_loss(
            selected,
            advantages,
            total_action_count=total_action_count,
        )


def test_masked_selected_policy_loss_excludes_revealed_actions() -> None:
    log_probs = torch.tensor(
        [[-0.1, -0.2, -0.3], [-0.4, -0.5, -0.6]],
        requires_grad=True,
    )
    order = torch.tensor([[2, 0, 1], [1, 2, 0]])
    credit = torch.tensor([[True, False, True], [False, True, False]])
    advantages = torch.tensor([1.0, -2.0], requires_grad=True)
    loss, metrics = masked_selected_action_policy_loss(
        log_probs,
        order,
        keep_count=2,
        advantages=advantages,
        credit_mask=credit,
    )
    # Selected credited actions are row 0 positions 2 and 0, plus row 1
    # position 1. Revealed/padded actions contribute no normalization mass.
    torch.testing.assert_close(loss, torch.tensor(-0.2))
    loss.backward()
    torch.testing.assert_close(
        log_probs.grad,
        torch.tensor([[-1 / 3, 0.0, -1 / 3], [0.0, 2 / 3, 0.0]]),
    )
    assert advantages.grad is None
    assert metrics["masked_policy_active_action_count"].item() == 3
    assert metrics["masked_policy_active_row_fraction"].item() == 1


def test_masked_selected_policy_loss_zero_action_is_differentiable() -> None:
    log_probs = torch.randn(2, 3, requires_grad=True)
    loss, metrics = masked_selected_action_policy_loss(
        log_probs,
        torch.tensor([[0, 1, 2], [2, 1, 0]]),
        keep_count=3,
        advantages=torch.tensor([1.0, -1.0]),
        credit_mask=torch.zeros((2, 3), dtype=torch.bool),
    )
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.zeros_like(log_probs))
    assert metrics["masked_policy_active_action_count"].item() == 0
    assert metrics["masked_policy_active_row_fraction"].item() == 0


def test_nonempty_bernoulli_scheduler_probabilities_normalize() -> None:
    logits = torch.tensor([[0.3, -0.7, 1.1]], requires_grad=True)
    eligible = torch.tensor([[True, True, True]])
    log_probabilities = []
    for bits in range(1, 8):
        action = torch.tensor(
            [[bool(bits & 1), bool(bits & 2), bool(bits & 4)]]
        )
        log_probabilities.append(
            nonempty_bernoulli_scheduler_log_prob(logits, action, eligible)
        )
    probabilities = torch.stack(log_probabilities)
    torch.testing.assert_close(probabilities.exp().sum(), torch.tensor(1.0))
    (-probabilities[0]).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_nonempty_bernoulli_scheduler_respects_eligibility_and_scores_action() -> None:
    logits = torch.tensor(
        [[-30.0, 0.4, -0.2, 1.0], [0.1, -30.0, 0.5, -0.4]]
    )
    eligible = torch.tensor(
        [[False, True, True, True], [True, False, True, True]]
    )
    generator = torch.Generator().manual_seed(81246)
    actions = sample_nonempty_bernoulli_scheduler_actions(
        logits,
        eligible,
        generator=generator,
    )

    assert isinstance(actions, BernoulliSchedulerActions)
    assert actions.commit_mask.shape == logits.shape
    assert actions.commit_mask.any(dim=1).all()
    assert not actions.commit_mask[~eligible].any()
    assert torch.equal(actions.keep_count, actions.commit_mask.sum(dim=1))
    torch.testing.assert_close(
        actions.log_prob,
        nonempty_bernoulli_scheduler_log_prob(
            logits, actions.commit_mask, eligible
        ),
    )


def test_nonempty_bernoulli_scheduler_handles_collapsed_negative_logits() -> None:
    logits = torch.tensor([[-1000.0, -1001.0, -1002.0]])
    eligible = torch.ones_like(logits, dtype=torch.bool)
    actions = sample_nonempty_bernoulli_scheduler_actions(
        logits,
        eligible,
        generator=torch.Generator().manual_seed(9281),
    )
    assert actions.commit_mask.sum().item() == 1
    assert torch.isfinite(actions.log_prob).all()


@pytest.mark.parametrize(
    ("action", "message"),
    [
        (torch.tensor([[False, False]]), "nonempty"),
        (torch.tensor([[True, False]]), "ineligible"),
    ],
)
def test_nonempty_bernoulli_scheduler_rejects_invalid_action(
    action: torch.Tensor, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        nonempty_bernoulli_scheduler_log_prob(
            torch.zeros(1, 2),
            action,
            torch.tensor([[False, True]]),
        )


def test_discrete_diffusion_dpo_matches_masked_log_ratio_formula() -> None:
    chosen = torch.tensor(
        [[-0.2, -0.4, -0.6], [-0.1, -0.2, -0.3]], requires_grad=True
    )
    rejected = torch.tensor(
        [[-0.5, -0.3, -0.8], [-0.7, -0.4, -0.2]], requires_grad=True
    )
    chosen_reference = torch.tensor(
        [[-0.4, -0.4, -0.7], [-0.3, -0.1, -0.3]], requires_grad=True
    )
    rejected_reference = torch.tensor(
        [[-0.4, -0.6, -0.8], [-0.4, -0.4, -0.5]], requires_grad=True
    )
    chosen_mask = torch.tensor([[True, False, True], [True, True, False]])
    rejected_mask = torch.tensor([[False, True, True], [True, False, True]])
    clean_fraction = torch.tensor([0.0, 0.5])

    loss, metrics = discrete_diffusion_dpo_loss(
        chosen,
        chosen_reference,
        rejected,
        rejected_reference,
        chosen_mask,
        rejected_mask,
        clean_fraction,
        beta=2.0,
        remasking_rate=0.5,
    )

    expected_weight = torch.tensor([1.0, 2.5])
    chosen_score = expected_weight * torch.tensor([0.3, 0.1])
    rejected_score = expected_weight * torch.tensor([0.3, 0.0])
    expected_margin = 2.0 * (chosen_score - rejected_score)
    torch.testing.assert_close(metrics["d2_dpo_time_weight"], expected_weight)
    torch.testing.assert_close(metrics["d2_dpo_margin"], expected_margin)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(-expected_margin).mean())
    assert metrics["d2_dpo_active_pairs"].tolist() == [True, True]

    loss.backward()
    assert chosen.grad is not None and rejected.grad is not None
    assert chosen.grad[chosen_mask].lt(0).all()
    assert rejected.grad[rejected_mask].gt(0).all()
    assert chosen_reference.grad is None
    assert rejected_reference.grad is None


def test_discrete_diffusion_dpo_identical_policy_has_log_two_loss() -> None:
    current = torch.tensor([[-0.2, -0.5], [-0.7, -0.1]], requires_grad=True)
    reference = current.detach().clone().requires_grad_(True)
    masked = torch.tensor([[True, False], [False, False]])
    loss, metrics = discrete_diffusion_dpo_loss(
        current,
        reference,
        current,
        reference,
        masked,
        masked,
        torch.tensor([0.25, 0.75]),
        beta=1.0,
    )
    torch.testing.assert_close(loss, torch.log(torch.tensor(2.0)))
    assert metrics["d2_dpo_active_pairs"].tolist() == [True, False]


@pytest.mark.parametrize(
    ("clean_fraction", "beta", "remasking_rate", "message"),
    [
        (torch.tensor([1.0]), 1.0, 0.0, "lie in"),
        (torch.tensor([0.5]), 0.0, 0.0, "beta"),
        (torch.tensor([0.5]), 1.0, -0.1, "remasking rate"),
    ],
)
def test_discrete_diffusion_dpo_rejects_invalid_parameters(
    clean_fraction: torch.Tensor,
    beta: float,
    remasking_rate: float,
    message: str,
) -> None:
    values = torch.zeros(1, 2)
    masked = torch.tensor([[True, False]])
    with pytest.raises(ValueError, match=message):
        discrete_diffusion_dpo_loss(
            values,
            values,
            values,
            values,
            masked,
            masked,
            clean_fraction,
            beta=beta,
            remasking_rate=remasking_rate,
        )


def test_discrete_diffusion_dpo_rejects_nonfinite_active_log_probability() -> None:
    values = torch.tensor([[float("-inf"), 0.0]])
    masked = torch.tensor([[True, False]])
    with pytest.raises(ValueError, match="finite"):
        discrete_diffusion_dpo_loss(
            values,
            torch.zeros_like(values),
            torch.zeros_like(values),
            torch.zeros_like(values),
            masked,
            masked,
            torch.tensor([0.5]),
            beta=1.0,
        )


def test_discrete_diffusion_dpo_ignores_nonfinite_unmasked_positions() -> None:
    current = torch.tensor([[float("-inf"), -0.2]])
    reference = torch.tensor([[float("-inf"), -0.2]])
    masked = torch.tensor([[False, True]])
    loss, metrics = discrete_diffusion_dpo_loss(
        current,
        reference,
        current,
        reference,
        masked,
        masked,
        torch.tensor([0.5]),
        beta=1.0,
    )
    torch.testing.assert_close(loss, torch.log(torch.tensor(2.0)))
    torch.testing.assert_close(metrics["d2_dpo_margin"], torch.zeros(1))


def test_discrete_diffusion_dpo_vrpo_averages_scores_before_dpo() -> None:
    chosen = torch.tensor(
        [[[-0.2, -0.4]], [[-0.1, -0.3]]], requires_grad=True
    )
    rejected = torch.tensor(
        [[[-0.5, -0.2]], [[-0.4, -0.2]]], requires_grad=True
    )
    reference = torch.zeros_like(chosen, requires_grad=True)
    masks = torch.ones_like(chosen, dtype=torch.bool)
    clean_fraction = torch.tensor([[0.0], [0.5]])
    sample_weights = torch.tensor([0.25, 0.75])

    loss, metrics = discrete_diffusion_dpo_loss(
        chosen,
        reference,
        rejected,
        reference,
        masks,
        masks,
        clean_fraction,
        beta=2.0,
        sample_weights=sample_weights,
    )

    # Sample margins before beta are 0.1 and 0.4, then VRPO averages the
    # likelihood-ratio scores before applying the nonlinear DPO transform.
    expected_margin = torch.tensor([2.0 * (0.25 * 0.1 + 0.75 * 0.4)])
    torch.testing.assert_close(metrics["d2_dpo_margin"], expected_margin)
    torch.testing.assert_close(
        loss, torch.nn.functional.softplus(-expected_margin).mean()
    )
    torch.testing.assert_close(
        metrics["d2_dpo_score_sample_variance"], torch.tensor([0.0225])
    )
    assert metrics["d2_dpo_sample_count"].tolist() == [2.0]

    loss.backward()
    assert chosen.grad is not None and chosen.grad.lt(0).all()
    assert rejected.grad is not None and rejected.grad.gt(0).all()
    assert reference.grad is None


@pytest.mark.parametrize(
    ("sample_weights", "message"),
    [
        (torch.tensor([1.0]), "one value per sample"),
        (torch.tensor([0.4, 0.4]), "sum to one"),
        (torch.tensor([1.1, -0.1]), "nonnegative"),
    ],
)
def test_discrete_diffusion_dpo_vrpo_rejects_invalid_weights(
    sample_weights: torch.Tensor, message: str
) -> None:
    values = torch.zeros(2, 1, 2)
    masks = torch.ones_like(values, dtype=torch.bool)
    with pytest.raises(ValueError, match=message):
        discrete_diffusion_dpo_loss(
            values,
            values,
            values,
            values,
            masks,
            masks,
            torch.tensor([[0.25], [0.75]]),
            beta=1.0,
            sample_weights=sample_weights,
        )


def test_dgpo_credit_is_uniform_for_identical_policy_and_reference() -> None:
    logits = torch.tensor(
        [
            [[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [3.0, -2.0, 0.0]],
            [[-1.0, 0.0, 1.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        requires_grad=True,
    )
    valid = torch.tensor([[True, True, False], [True, True, True]])

    weights, metrics = distribution_guided_token_credit_weights(
        logits, logits.clone(), valid
    )

    assert torch.equal(weights[valid], torch.ones_like(weights[valid]))
    assert torch.equal(weights[~valid], torch.zeros_like(weights[~valid]))
    assert not weights.requires_grad
    assert metrics["dgpo_hellinger_squared_mean"].item() == pytest.approx(0.0)
    assert metrics["dgpo_effective_token_fraction"].item() == pytest.approx(1.0)


def test_dgpo_credit_prefers_uncertain_bounded_reference_deviation() -> None:
    # Both actions differ from the reference. The first policy action remains
    # uncertain, while the second is nearly deterministic and is suppressed by
    # entropy gating despite a large bounded distribution shift.
    policy = torch.tensor(
        [[[0.0, 0.0, -6.0], [8.0, -8.0, -8.0], [0.0, 0.0, 0.0]]]
    )
    reference = torch.tensor(
        [[[-6.0, 0.0, 0.0], [-8.0, 8.0, -8.0], [0.0, 0.0, 0.0]]]
    )
    valid = torch.tensor([[True, True, False]])

    weights, metrics = distribution_guided_token_credit_weights(
        policy,
        reference,
        valid,
        temperature=0.5,
        entropy_exponent=1.0,
    )

    assert weights[0, 0] > weights[0, 1]
    assert weights[0, :2].mean().item() == pytest.approx(1.0)
    assert 0.0 <= metrics["dgpo_hellinger_squared_mean"].item() <= 1.0
    assert 0.0 < metrics["dgpo_effective_token_fraction"].item() <= 1.0


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf")])
def test_dgpo_credit_rejects_invalid_temperature(temperature: float) -> None:
    logits = torch.zeros(1, 1, 3)
    with pytest.raises(ValueError, match="temperature"):
        distribution_guided_token_credit_weights(
            logits,
            logits,
            torch.ones(1, 1, dtype=torch.bool),
            temperature=temperature,
        )


def test_hapo_credit_amplifies_high_entropy_without_flipping_reward_sign() -> None:
    entropy = torch.tensor(
        [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]],
        requires_grad=True,
    )
    advantages = torch.tensor([2.0, -2.0], requires_grad=True)
    valid = torch.ones_like(entropy, dtype=torch.bool)

    shaped, metrics = hindsight_aware_token_advantages(
        entropy,
        advantages,
        valid,
        group_size=2,
        alpha=0.5,
        capacity_bound=2.0,
    )

    centered = entropy.detach() - entropy.detach().mean()
    standardized = centered / centered.square().mean().sqrt()
    capacity = standardized.clamp(-1.0, 1.0)
    expected = advantages.detach()[:, None] + (
        0.5 * advantages.detach().sign()[:, None] * capacity
    )
    torch.testing.assert_close(shaped, expected)
    assert shaped[0, -1].abs() > advantages[0].abs()
    assert shaped[0, 0].abs() < advantages[0].abs()
    assert shaped[1, -1].abs() > advantages[1].abs()
    assert shaped[1, 0].abs() < advantages[1].abs()
    assert torch.equal(shaped.sign(), advantages.detach().sign()[:, None].expand_as(shaped))
    assert not shaped.requires_grad
    assert metrics["hapo_sign_violation_count"].item() == 0
    assert metrics["hapo_positive_high_entropy_amplification"].item() > 0.0
    assert metrics["hapo_negative_high_entropy_amplification"].item() > 0.0


def test_hapo_default_uses_paper_selected_alpha() -> None:
    entropy = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    advantages = torch.tensor([1.0, -1.0])
    valid = torch.ones_like(entropy, dtype=torch.bool)

    default, _ = hindsight_aware_token_advantages(
        entropy, advantages, valid, group_size=2
    )
    explicit, _ = hindsight_aware_token_advantages(
        entropy, advantages, valid, group_size=2, alpha=0.2
    )

    torch.testing.assert_close(default, explicit)


def test_hapo_credit_uses_exact_uniform_fallback_for_constant_entropy() -> None:
    entropy = torch.full((4, 3), 0.7)
    advantages = torch.tensor([1.0, -2.0, 0.0, 3.0])
    valid = torch.tensor(
        [[True, True, False], [True, False, False], [True, True, True], [True, True, False]]
    )

    shaped, metrics = hindsight_aware_token_advantages(
        entropy, advantages, valid, group_size=2
    )

    expected = advantages[:, None].expand_as(entropy).masked_fill(~valid, 0.0)
    assert torch.equal(shaped, expected)
    assert metrics["hapo_capacity_std"].item() == pytest.approx(0.0)
    assert metrics["hapo_degenerate_group_fraction"].item() == pytest.approx(1.0)


def test_hapo_credit_normalizes_each_group_and_ignores_padding() -> None:
    entropy = torch.tensor(
        [
            [0.0, 1.0, 999.0],
            [2.0, 3.0, -999.0],
            [10.0, 12.0, 9999.0],
            [14.0, 16.0, -9999.0],
        ],
        requires_grad=True,
    )
    advantages = torch.ones(4, requires_grad=True)
    valid = torch.tensor(
        [[True, True, False], [True, True, False], [True, True, False], [True, True, False]]
    )

    shaped, metrics = hindsight_aware_token_advantages(
        entropy, advantages, valid, group_size=2, alpha=0.5, capacity_bound=4.0
    )

    torch.testing.assert_close(shaped[:2, :2], shaped[2:, :2])
    assert torch.equal(shaped[:, 2], torch.zeros(4))
    assert not shaped.requires_grad
    assert metrics["hapo_standardized_entropy_mean"].item() == pytest.approx(0.0)
    assert metrics["hapo_standardized_entropy_std"].item() == pytest.approx(1.0)
    assert metrics["hapo_degenerate_group_fraction"].item() == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"group_size": 1}, "group_size"),
        ({"group_size": 3}, "divisible"),
        ({"group_size": 2, "alpha": 0.0}, "alpha"),
        ({"group_size": 2, "alpha": 1.1}, "alpha"),
        ({"group_size": 2, "capacity_bound": 1.0}, "capacity_bound"),
    ],
)
def test_hapo_credit_rejects_invalid_controls(
    kwargs: dict[str, float | int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        hindsight_aware_token_advantages(
            torch.zeros(2, 2),
            torch.ones(2),
            torch.ones(2, 2, dtype=torch.bool),
            **kwargs,
        )


def test_gcpo_credit_uses_rank_percentiles_and_preserves_mean() -> None:
    positive = torch.tensor(
        [[[2.0, 0.0], [1.0, 1.0], [0.0, 2.0], [3.0, -1.0]]],
        requires_grad=True,
    )
    # Tokens 0 and 2 have stronger contrast than token 1. Token 3 is invalid
    # and must not affect the empirical CDF.
    negative = torch.tensor(
        [[[0.0, 2.0], [1.0, 1.0], [1.0, 1.0], [-1.0, 3.0]]]
    )
    valid = torch.tensor([[True, True, True, False]])

    weights, metrics = guidance_contrastive_token_credit_weights(
        positive, negative, valid
    )

    assert weights[0, 0] > weights[0, 2] > weights[0, 1]
    assert weights[valid].mean().item() == pytest.approx(1.0)
    assert weights[0, 3].item() == 0.0
    assert not weights.requires_grad
    assert metrics["gcpo_kl_max"] > metrics["gcpo_kl_mean"]
    assert metrics["gcpo_degenerate_row_fraction"].item() == 0.0
    assert metrics["gcpo_histogram_power"].item() == pytest.approx(
        math.log(0.2) / math.log(0.6) - 1.0
    )


def test_gcpo_credit_has_uniform_fallback_for_no_contrast() -> None:
    logits = torch.randn(2, 4, 3)
    valid = torch.tensor(
        [[True, True, False, False], [False, True, True, True]]
    )

    weights, metrics = guidance_contrastive_token_credit_weights(
        logits, logits.clone(), valid
    )

    assert torch.equal(weights[valid], torch.ones_like(weights[valid]))
    assert torch.equal(weights[~valid], torch.zeros_like(weights[~valid]))
    assert metrics["gcpo_degenerate_row_fraction"].item() == 1.0
    assert metrics["gcpo_effective_token_fraction"].item() == pytest.approx(1.0)


def test_gcpo_raw_histogram_scale_is_positive_and_not_mean_one() -> None:
    positive = torch.tensor([[[3.0, 0.0], [1.0, 1.0], [0.0, 2.0]]])
    negative = torch.tensor([[[0.0, 3.0], [1.0, 1.0], [1.0, 1.0]]])
    valid = torch.ones(1, 3, dtype=torch.bool)

    weights, _ = guidance_contrastive_token_credit_weights(
        positive, negative, valid, preserve_mean=False
    )

    ordered = weights[0].sort().values
    histogram_power = math.log(0.2) / math.log(0.6) - 1.0
    torch.testing.assert_close(
        ordered,
        torch.tensor(
            [(1.0 / 3.0) ** histogram_power,
             (2.0 / 3.0) ** histogram_power,
             1.0]
        ),
    )
    assert weights.mean().item() < 1.0


def test_gcpo_partial_ties_receive_equal_credit() -> None:
    positive = torch.tensor(
        [[[2.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]]
    )
    negative = torch.tensor(
        [[[0.0, 2.0], [0.0, 2.0], [1.0, 1.0], [1.0, 1.0]]]
    )
    valid = torch.ones(1, 4, dtype=torch.bool)

    weights, _ = guidance_contrastive_token_credit_weights(
        positive, negative, valid
    )

    assert weights[0, 0].item() == pytest.approx(weights[0, 1].item())


@pytest.mark.parametrize(
    ("top_fraction", "target_mass"),
    [(0.0, 0.8), (0.4, 1.0), (0.8, 0.4), (float("nan"), 0.8)],
)
def test_gcpo_rejects_invalid_histogram_fractions(
    top_fraction: float, target_mass: float
) -> None:
    logits = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="histogram fractions"):
        guidance_contrastive_token_credit_weights(
            logits,
            logits,
            torch.ones(1, 2, dtype=torch.bool),
            top_fraction=top_fraction,
            target_mass=target_mass,
        )


def test_gcpo_credit_rejects_empty_trajectory() -> None:
    logits = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="valid token"):
        guidance_contrastive_token_credit_weights(
            logits,
            logits,
            torch.zeros(1, 2, dtype=torch.bool),
        )


def test_gcpo_negative_condition_rotates_only_active_support_outputs() -> None:
    batch = {
        "inputs": torch.tensor([[99], [88]]),
        "support_inputs": torch.tensor(
            [[[10], [20], [30]], [[40], [50], [0]]]
        ),
        "support_labels": torch.tensor(
            [[[11], [21], [31]], [[41], [51], [7]]]
        ),
        "support_mask": torch.tensor(
            [[True, True, True], [True, True, False]]
        ),
    }

    negative = cyclic_support_output_negative_condition(batch)

    assert negative["support_labels"].squeeze(-1).tolist() == [
        [31, 11, 21],
        [51, 41, 7],
    ]
    assert negative["support_inputs"] is batch["support_inputs"]
    assert negative["inputs"] is batch["inputs"]
    assert negative["support_labels"] is not batch["support_labels"]
    assert batch["support_labels"].squeeze(-1).tolist() == [
        [11, 21, 31],
        [41, 51, 7],
    ]


def test_gcpo_negative_condition_rejects_single_support_rows() -> None:
    batch = {
        "support_inputs": torch.zeros(1, 2, 3, dtype=torch.long),
        "support_labels": torch.zeros(1, 2, 3, dtype=torch.long),
        "support_mask": torch.tensor([[True, False]]),
    }
    with pytest.raises(ValueError, match="at least two"):
        cyclic_support_output_negative_condition(batch)


def test_stability_weighted_scores_use_previous_to_current_kl() -> None:
    previous = torch.tensor([[[0.5, 0.5, 0.0], [0.9, 0.1, 0.0]]])
    current = torch.tensor([[[0.9, 0.1, 0.0], [0.9, 0.1, 0.0]]])
    base = torch.tensor([[0.9, 0.8]])

    scores, instability = stability_weighted_scores(
        current,
        previous,
        penalty=5.0,
        base_scores=base,
    )

    expected_kl = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    torch.testing.assert_close(instability, torch.tensor([[expected_kl, 0.0]]))
    torch.testing.assert_close(
        scores,
        torch.tensor([[0.9 * math.exp(-5.0 * expected_kl), 0.8]]),
    )
    assert scores[0, 1] > scores[0, 0]


def test_stability_weighted_scores_penalty_zero_is_base_policy() -> None:
    current = torch.softmax(torch.randn(2, 3, 5), dim=-1)
    previous = torch.softmax(torch.randn(2, 3, 5), dim=-1)
    base = torch.rand(2, 3)
    scores, instability = stability_weighted_scores(
        current,
        previous,
        penalty=0.0,
        base_scores=base,
    )
    torch.testing.assert_close(scores, base)
    assert bool((instability >= 0).all())


def test_taps_perturbs_only_early_window_and_preserves_token_norms() -> None:
    conditioning = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [2.0, -1.0, 4.0]],
            [[1.5, -2.0, 0.5], [3.0, 1.0, -1.0]],
            [[-1.0, 0.5, 2.0], [4.0, -2.0, 1.0]],
        ]
    )
    noise = torch.tensor(
        [
            [[0.2, -0.5, 1.0], [-0.7, 0.3, 0.4]],
            [[1.0, 0.1, -0.4], [0.6, -1.0, 0.5]],
            [[0.3, 0.8, -0.2], [-0.9, 0.2, 0.7]],
        ]
    )
    output, amplitude = time_annealed_conditioning_perturbation(
        conditioning,
        noise,
        torch.tensor([0.9, 0.6, 0.3]),
        maximum_scale=0.2,
        mixing_coefficient=0.5,
        start_remaining_fraction=0.9,
        end_remaining_fraction=0.3,
    )

    torch.testing.assert_close(amplitude, torch.tensor([0.2, 0.1, 0.0]))
    assert not torch.equal(output[0], conditioning[0])
    assert not torch.equal(output[1], conditioning[1])
    assert torch.equal(output[2], conditioning[2])
    torch.testing.assert_close(
        output.norm(dim=-1),
        conditioning.norm(dim=-1),
        atol=1e-6,
        rtol=1e-6,
    )


def test_taps_zero_scale_is_exact_control() -> None:
    conditioning = torch.randn(2, 3, 5)
    output, amplitude = time_annealed_conditioning_perturbation(
        conditioning,
        torch.randn_like(conditioning),
        torch.tensor([0.8, 0.5]),
        maximum_scale=0.0,
    )
    assert torch.equal(output, conditioning)
    assert torch.equal(amplitude, torch.zeros(2))


def test_lightning_decoupled_advantages_preserve_both_reward_rankings() -> None:
    components = torch.tensor(
        [[1.0, 0.5], [0.0, 0.5], [0.0, 1.0], [0.0, 0.0]]
    )
    advantages, active, metrics = decoupled_group_reward_advantages(
        components,
        group_size=4,
    )
    assert active.tolist() == [True]
    assert advantages[0] > advantages[1]
    assert advantages[2] > advantages[1]
    torch.testing.assert_close(advantages.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        advantages.std(correction=0), torch.tensor(1.0), atol=1e-6, rtol=0
    )
    assert metrics["lightning_component_active"].tolist() == [[True, True]]


def test_lightning_correct_trajectory_nll_anchors_only_valid_success_actions() -> None:
    log_probs = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], requires_grad=True)
    valid = torch.tensor([[True, False], [True, True]])
    correct = torch.tensor([True, False])
    loss, count = correct_trajectory_token_nll(log_probs, valid, correct)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert count.item() == 1
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([[-1.0, 0.0], [0.0, 0.0]]))


def test_tree_positive_advantage_distillation_matches_sibling_token_mixture() -> None:
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    parent_log_probs = torch.log_softmax(logits, dim=-1)
    child_tokens = torch.tensor([[[1, 2], [2, 0], [0, 1], [1, 1]]])
    active = torch.tensor([[[True, False], [True, True], [True, True], [True, True]]])
    advantages = torch.tensor([[2.0, 1.0, -1.0, 0.0]])

    loss, metrics = tree_positive_advantage_distillation_loss(
        parent_log_probs,
        child_tokens,
        active,
        advantages,
        temperature=1.0,
    )

    weights = torch.softmax(torch.tensor([2.0, 1.0]), dim=0)
    first_kl = (weights * (weights.log() - torch.log(torch.tensor(1 / 3)))).sum()
    second_kl = -torch.log(torch.tensor(1 / 3))
    assert torch.allclose(loss, (first_kl + second_kl) / 2)
    assert metrics["tree_distill_active_cell_fraction"] == 1
    assert torch.allclose(metrics["tree_distill_target_support"], torch.tensor(1.5))
    loss.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_tree_positive_advantage_distillation_halts_without_positive_children() -> None:
    logits = torch.randn(2, 3, 4, requires_grad=True)
    loss, metrics = tree_positive_advantage_distillation_loss(
        torch.log_softmax(logits, dim=-1),
        torch.zeros(2, 2, 3, dtype=torch.long),
        torch.ones(2, 2, 3, dtype=torch.bool),
        torch.tensor([[0.0, -1.0], [-2.0, 0.0]]),
        temperature=0.5,
    )
    assert loss == 0
    assert metrics["tree_distill_active_cell_fraction"] == 0
    loss.backward()
    assert logits.grad is not None and torch.equal(logits.grad, torch.zeros_like(logits))


def test_espo_sequence_elbo_is_length_and_mask_probability_normalized() -> None:
    selected = torch.tensor(
        [
            [[-1.0, -2.0], [-3.0, -4.0]],
            [[-5.0, -6.0], [-7.0, -8.0]],
        ]
    )
    masks = torch.tensor(
        [
            [[True, False], [False, True]],
            [[False, True], [True, False]],
        ]
    )
    eligible = torch.ones(2, 2, dtype=torch.bool)
    probabilities = torch.full((2, 2), 0.5)
    scores, active = espo_sequence_elbo_scores(
        selected,
        masks,
        eligible,
        probabilities,
        torch.tensor([0.25, 0.75]),
    )

    # Each selected log probability is divided by q=.5 and length=2, then
    # averaged using the fixed MC weights.
    # Completion 0: .25 * (-1 / .5 / 2) +
    #               .75 * (-6 / .5 / 2) = -4.75.
    torch.testing.assert_close(scores, torch.tensor([-4.75, -6.25]))
    assert active.tolist() == [True, True]


def test_espo_clipped_loss_has_ratio_one_on_behavior_and_nonnegative_k2() -> None:
    current = torch.tensor([-2.0, -1.0], requires_grad=True)
    advantages = torch.tensor([1.0, -1.0])
    loss, metrics = espo_clipped_sequence_loss(
        current,
        current.detach().clone(),
        torch.tensor([-2.5, -0.5]),
        advantages,
        torch.tensor([True, True]),
        group_size=2,
        clip_low=0.2,
        clip_high=0.2,
        kl_coefficient=0.01,
    )

    torch.testing.assert_close(metrics["espo_ratio"], torch.ones(2))
    assert bool((metrics["espo_k2"] >= 0).all())
    loss.backward()
    assert current.grad is not None and torch.isfinite(current.grad).all()


def test_espo_reports_conditional_clip_bypasses_separately() -> None:
    behavior = torch.zeros(4)
    current = torch.log(torch.tensor([2.0, 0.5, 2.0, 0.5])).requires_grad_()
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0])
    loss, metrics = espo_clipped_sequence_loss(
        current,
        behavior,
        behavior,
        advantages,
        torch.ones(4, dtype=torch.bool),
        group_size=4,
        clip_low=0.2,
        clip_high=0.2,
        kl_coefficient=0.0,
    )

    assert metrics["espo_outside_clip"].tolist() == [True, True, True, True]
    assert metrics["espo_clipped"].tolist() == [True, False, False, True]
    assert metrics["espo_clip_bypass"].tolist() == [False, True, True, False]
    torch.testing.assert_close(
        metrics["espo_log_ratio"], current.detach(), rtol=1e-6, atol=1e-6
    )
    loss.backward()
    assert current.grad is not None and torch.isfinite(current.grad).all()


def test_stable_drl_unconditionally_clips_and_normalizes_within_prompt() -> None:
    behavior = torch.zeros(8)
    current = torch.tensor(
        [10.0, -10.0, 0.0, 0.0, 10.0, -10.0, 1.0, -1.0],
        requires_grad=True,
    )
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5] * 2)
    loss, metrics = espo_clipped_sequence_loss(
        current,
        behavior,
        behavior,
        advantages,
        torch.ones(8, dtype=torch.bool),
        group_size=4,
        clip_low=0.2,
        clip_high=0.2,
        kl_coefficient=0.0,
        surrogate_mode="stable_drl",
        stable_log_clip=2.0,
    )

    weights = metrics["espo_stable_weight"].reshape(2, 4)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert metrics["espo_stable_log_ratio"].abs().max() == 2
    loss.backward()
    assert current.grad is not None and torch.isfinite(current.grad).all()


def test_wd1_global_weights_match_positive_and_negative_softmaxes() -> None:
    scores = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
    rewards = torch.tensor([1.0, 0.0, 3.0, 1.0])
    loss, metrics = wd1_weighted_log_likelihood_loss(
        scores,
        rewards,
        group_size=2,
        temperature=1.0,
        normalization="global",
    )

    advantages = torch.tensor([0.5, -0.5, 1.0, -1.0])
    positive = torch.softmax(advantages, dim=0)
    negative = torch.softmax(-advantages, dim=0)
    torch.testing.assert_close(metrics["wd1_positive_weights"], positive)
    torch.testing.assert_close(metrics["wd1_negative_weights"], negative)
    torch.testing.assert_close(loss, ((negative - positive) * scores).sum())
    loss.backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()


def test_wd1_group_weights_do_not_compete_across_arc_prompts() -> None:
    scores = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    rewards = torch.tensor([1.0, 0.0, 100.0, 100.0])
    loss, metrics = wd1_weighted_log_likelihood_loss(
        scores,
        rewards,
        group_size=2,
        normalization="group",
    )

    # The unanimous second puzzle has identical positive/negative weights and
    # therefore contributes exactly zero despite its unrelated reward scale.
    torch.testing.assert_close(metrics["wd1_weight_difference"][2:], torch.zeros(2))
    assert loss.item() != 0


def test_wd1_halts_when_every_completion_has_equal_reward() -> None:
    scores = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
    loss, metrics = wd1_weighted_log_likelihood_loss(
        scores,
        torch.ones(4),
        group_size=2,
        normalization="global",
    )

    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(metrics["wd1_weight_difference"], torch.zeros(4))


def test_gempo_linear_projects_each_reward_group_to_unit_mass() -> None:
    scores = torch.tensor([-2.0, -1.0, -0.5, -0.25], requires_grad=True)
    rewards = torch.tensor([0.0, 1.0, 2.0, 3.0])
    loss, metrics = gempo_weighted_log_likelihood_loss(
        scores, rewards, group_size=4, temperature=1.0, negative_floor=0.0,
    )
    torch.testing.assert_close(
        metrics["gempo_weights"], torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        atol=2e-5, rtol=2e-5,
    )
    assert float(metrics["gempo_negative_mass"].item()) == 0.0
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([0.0, 0.0, 0.0, -1.0]))


def test_gempo_negative_floor_repels_bad_samples_and_stays_normalized() -> None:
    scores = torch.tensor([-2.0, -1.0, -0.5, -0.25], requires_grad=True)
    rewards = torch.tensor([0.0, 1.0, 2.0, 3.0])
    loss, metrics = gempo_weighted_log_likelihood_loss(
        scores, rewards, group_size=4, temperature=1.0, negative_floor=-0.25,
    )
    expected = torch.tensor([[-0.25, -0.25, 0.25, 1.25]])
    torch.testing.assert_close(metrics["gempo_weights"], expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(metrics["gempo_weights"].sum(dim=1), torch.ones(1))
    assert float(metrics["gempo_negative_mass"].item()) == pytest.approx(0.5)
    assert float(metrics["gempo_positive_mass"].item()) == pytest.approx(1.5)
    assert float(metrics["gempo_negative_fraction"].item()) == pytest.approx(0.5)
    loss.backward()
    torch.testing.assert_close(scores.grad, -expected.reshape(-1))


def test_gempo_rejects_positive_floor_and_nonfinite_inputs() -> None:
    scores = torch.zeros(4)
    rewards = torch.arange(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="nonpositive"):
        gempo_weighted_log_likelihood_loss(
            scores, rewards, group_size=4, negative_floor=0.1,
        )
    rewards[-1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        gempo_weighted_log_likelihood_loss(scores, rewards, group_size=4)


def test_raster_actions_have_deterministic_order_and_no_position_likelihood() -> None:
    logits = torch.tensor(
        [
            [[3.0, 1.0, -2.0], [1.0, 3.0, -2.0], [2.0, 2.0, -2.0]],
            [[1.0, 3.0, -2.0], [3.0, 1.0, -2.0], [2.0, 2.0, -2.0]],
        ]
    )
    actions = sample_raster_actions(
        logits,
        keep_count=2,
        mask_token_id=2,
        token_temperature=1.0,
        generator=torch.Generator().manual_seed(17),
    )

    expected_order = torch.arange(3).expand(2, -1)
    torch.testing.assert_close(actions.position_order, expected_order)
    torch.testing.assert_close(actions.position_log_prob, torch.zeros(2))
    torch.testing.assert_close(actions.latent_position_prefix_log_prob, torch.zeros(2))
    selected = actions.token_log_probs_by_value.gather(-1, actions.tokens.unsqueeze(-1)).squeeze(-1)[:, :2]
    torch.testing.assert_close(actions.token_log_prob, selected.mean(dim=1))
    torch.testing.assert_close(actions.latent_action_log_prob, selected.sum(dim=1))
    committed = apply_position_action(
        actions.tokens,
        actions.position_order,
        keep_count=2,
        mask_token_id=2,
    )
    assert torch.equal(committed[:, :2], actions.tokens[:, :2])
    assert torch.equal(committed[:, 2], torch.full((2,), 2))


def test_transform_augmented_grpo_pools_all_view_rollouts_without_pairing() -> None:
    # Each individual two-sample view is unanimous and would supply zero local
    # GRPO credit. Pooling all transformed samples activates the prompt.
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
    advantages, active, metrics = transform_augmented_group_advantages(
        rewards,
        prompt_count=1,
        augmentation_views=2,
        group_size=2,
    )

    assert active.tolist() == [True]
    torch.testing.assert_close(advantages, torch.tensor([1.0, 1.0, -1.0, -1.0]))
    assert metrics["ta_zero_gradient_view_fraction"].item() == 1.0


def test_transform_augmented_center_only_is_dr_grpo_scaling() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    advantages, active, metrics = transform_augmented_group_advantages(
        rewards,
        prompt_count=2,
        augmentation_views=2,
        group_size=2,
        normalization="center_only",
    )

    assert active.tolist() == [True, False]
    torch.testing.assert_close(advantages[:4], torch.tensor([0.75, -0.25, -0.25, -0.25]))
    torch.testing.assert_close(advantages[4:], torch.zeros(4))
    torch.testing.assert_close(metrics["ta_group_mean_reward"], torch.tensor([0.25, 1.0]))


def test_pass_at_one_grpo_exactly_recovers_binary_grpo() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    expected, expected_active = group_relative_advantages(rewards, group_size=4)
    actual, actual_active, metrics = pass_at_k_grpo_advantages(
        rewards,
        group_size=4,
        target_k=1,
    )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_active, expected_active)
    torch.testing.assert_close(metrics["pkpo_fail_weight"], torch.ones(2, 4))


def test_pass_at_two_grpo_uses_asymmetric_leave_one_out_weights() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0])
    advantages, active, metrics = pass_at_k_grpo_advantages(
        rewards,
        group_size=4,
        target_k=2,
    )

    assert active.tolist() == [True]
    torch.testing.assert_close(
        metrics["pkpo_fail_weight"],
        torch.tensor([[1.0, 2 / 3, 2 / 3, 2 / 3]]),
    )
    # The rare correct candidate retains full weight; wrong candidates receive
    # the smaller probability that one additional sibling draw also fails.
    assert advantages[0] > 0
    assert torch.all(advantages[1:] < 0)
    assert metrics["pkpo_pass_at_k_estimate"].item() == pytest.approx(0.5)


def test_pass_at_two_grpo_drops_saturated_and_dead_groups() -> None:
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    advantages, active, metrics = pass_at_k_grpo_advantages(
        rewards,
        group_size=4,
        target_k=2,
    )

    assert active.tolist() == [False, False]
    assert torch.count_nonzero(advantages) == 0
    torch.testing.assert_close(metrics["pkpo_pass_at_k_estimate"], torch.tensor([1.0, 0.0]))


def test_binary_sign_keeps_all_fail_and_all_pass_groups_active() -> None:
    rewards = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    advantages, active, metrics = binary_sign_advantages(rewards, group_size=4)

    assert active.tolist() == [True, True, True]
    torch.testing.assert_close(
        advantages,
        torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0]),
    )
    assert metrics["sign_all_fail_group_fraction"].tolist() == [1.0, 0.0, 0.0]
    assert metrics["sign_all_pass_group_fraction"].tolist() == [0.0, 1.0, 0.0]
    assert metrics["sign_mixed_group_fraction"].tolist() == [0.0, 0.0, 1.0]


@pytest.mark.parametrize(
    "rewards",
    [torch.tensor([0.0, 0.5]), torch.tensor([0.0, float("nan")])],
)
def test_binary_sign_rejects_nonbinary_rewards(rewards: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="finite binary verifier"):
        binary_sign_advantages(rewards, group_size=2)


def test_rl_zvp_shapes_only_zero_variance_exact_groups() -> None:
    rewards = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    entropies = torch.tensor(
        [
            [0.2, 0.8, 0.0],
            [0.4, 1.0, 0.0],
            [0.3, 0.7, 0.0],
            [0.5, 0.9, 0.0],
            [0.6, 0.2, 0.0],
            [0.1, 0.4, 0.0],
        ]
    )
    valid = torch.tensor([[True, True, False]]).expand_as(entropies)
    maxima = torch.tensor([0.8, 1.0, 0.7, 0.9, 0.6, 0.4])

    advantages, active, metrics = rl_zvp_token_advantages(
        rewards,
        entropies,
        valid,
        maxima,
        group_size=2,
        alpha=0.5,
    )

    torch.testing.assert_close(
        advantages[:2],
        torch.tensor([[-0.3, 0.0, 0.0], [-0.3, 0.0, 0.0]]),
    )
    torch.testing.assert_close(
        advantages[2:4],
        torch.tensor([[0.15, 0.35, 0.0], [0.25, 0.45, 0.0]]),
    )
    assert torch.count_nonzero(advantages[4:]) == 0
    assert active.tolist() == [True, True, False]
    assert metrics["rl_zvp_all_fail_group_fraction"].tolist() == [1.0, 0.0, 0.0]
    assert metrics["rl_zvp_all_pass_group_fraction"].tolist() == [0.0, 1.0, 0.0]
    assert metrics["rl_zvp_mixed_group_fraction"].tolist() == [0.0, 0.0, 1.0]


def test_rl_zvp_rejects_incorrect_response_entropy_maximum() -> None:
    with pytest.raises(ValueError, match="maximum is below"):
        rl_zvp_token_advantages(
            torch.tensor([0.0, 0.0]),
            torch.tensor([[0.2], [0.8]]),
            torch.ones(2, 1, dtype=torch.bool),
            torch.tensor([0.1, 0.8]),
            group_size=2,
        )


def test_spg_bounds_coincide_for_identical_full_mask_samples() -> None:
    selected = torch.tensor(
        [[[-0.2, -0.8], [-0.4, -1.2]], [[-0.2, -0.8], [-0.4, -1.2]]],
        requires_grad=True,
    )
    masks = torch.ones_like(selected, dtype=torch.bool)
    eligible = torch.ones(2, 2, dtype=torch.bool)
    loss, metrics = sandwiched_policy_gradient_loss(
        selected,
        masks,
        eligible,
        torch.tensor([1.0, -1.0]),
        torch.ones(2, 2),
        torch.ones(2, 2),
        eubo_beta=1.5,
        mixture_weight=0.5,
    )

    torch.testing.assert_close(metrics["spg_eubo_score"], metrics["spg_elbo_score"])
    assert metrics["spg_active_rows"].tolist() == [True, True]
    assert loss.isfinite()
    loss.backward()
    assert selected.grad is not None
    assert (selected.grad[:, 0] < 0).all()
    assert (selected.grad[:, 1] > 0).all()


def test_spg_negative_eubo_emphasizes_high_confidence_sample() -> None:
    selected = torch.tensor([[[-0.1]], [[-4.0]]], requires_grad=True)
    loss, metrics = sandwiched_policy_gradient_loss(
        selected,
        torch.ones_like(selected, dtype=torch.bool),
        torch.ones(1, 1, dtype=torch.bool),
        torch.tensor([-1.0]),
        torch.ones(2, 1),
        torch.ones(2, 1),
        eubo_beta=1.5,
        mixture_weight=1.0,
    )

    assert metrics["spg_eubo_score"].item() > metrics["spg_elbo_score"].item()
    loss.backward()
    assert selected.grad is not None
    assert selected.grad[0, 0, 0] > selected.grad[1, 0, 0] > 0


def test_spg_handles_partial_token_coverage_and_empty_sample() -> None:
    selected = torch.tensor(
        [[[-0.5, -1.0]], [[-0.4, -0.8]], [[-0.3, -0.6]]],
        requires_grad=True,
    )
    masks = torch.tensor([[[False, False]], [[True, False]], [[False, False]]])
    loss, metrics = sandwiched_policy_gradient_loss(
        selected,
        masks,
        torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([1.0]),
        torch.tensor([[0.0], [0.5], [0.0]]),
        torch.ones(3, 1),
        eubo_beta=1.5,
        mixture_weight=0.5,
    )

    assert loss.isfinite()
    assert metrics["spg_token_coverage"].item() == pytest.approx(0.5)
    loss.backward()
    assert selected.grad is not None
    assert torch.isfinite(selected.grad).all()


def test_spg_elbo_uses_nonuniform_schedule_increment_weights() -> None:
    selected = torch.tensor([[[-1.0]], [[-3.0]]], requires_grad=True)
    _loss, metrics = sandwiched_policy_gradient_loss(
        selected,
        torch.ones_like(selected, dtype=torch.bool),
        torch.ones(1, 1, dtype=torch.bool),
        torch.tensor([1.0]),
        torch.ones(2, 1),
        torch.tensor([[3.0], [1.0]]),
        eubo_beta=1.5,
        mixture_weight=0.5,
    )

    assert metrics["spg_elbo_score"].item() == pytest.approx(-1.5)


def test_x_prediction_flow_accumulates_reedits_and_hard_commits() -> None:
    current = torch.zeros(1, 3, 2)
    predicted = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    mask = torch.zeros_like(current)
    progress = torch.tensor([[0.0, 0.8, 0.2]])
    confidence = torch.tensor([[0.9, 0.5, 0.4]])

    state, next_progress, metrics = x_prediction_flow_step(
        current,
        predicted,
        mask,
        progress,
        confidence,
        minimum_step_fraction=1.0 / 256.0,
        reedit_margin=0.1,
    )

    # Cell 1 loses confidence relative to accumulated progress and resets.
    assert metrics["reedited"].tolist() == [[False, True, False]]
    assert next_progress[0, 1].item() == pytest.approx(0.5)
    torch.testing.assert_close(state[0, 1], 0.5 * predicted[0, 1])
    # Exactly one unfinished cell is promoted as the hard context anchor.
    assert metrics["hard_committed"].sum().item() == 1
    assert metrics["hard_committed"][0, 0]
    assert next_progress[0, 0].item() == 1.0


def test_x_prediction_flow_terminal_is_clean_prediction() -> None:
    current = torch.randn(2, 4, 3)
    predicted = torch.randn_like(current)
    state, progress, metrics = x_prediction_flow_step(
        current,
        predicted,
        torch.zeros_like(current),
        torch.rand(2, 4),
        torch.rand(2, 4),
        terminal=True,
    )
    torch.testing.assert_close(state, predicted)
    assert torch.equal(progress, torch.ones_like(progress))
    assert metrics["hard_committed"].all()


def test_x_prediction_flow_spherical_interpolation_preserves_geometry() -> None:
    current = torch.tensor([[[2.0, 0.0]]])
    predicted = torch.tensor([[[0.0, 4.0]]])
    state, progress, metrics = x_prediction_flow_step(
        current,
        predicted,
        current,
        torch.zeros(1, 1),
        torch.zeros(1, 1),
        hard_commit=False,
        step_fraction_override=torch.full((1, 1), 0.5),
        interpolation="spherical",
    )

    expected = torch.full((2,), 2.0 / math.sqrt(2.0))
    torch.testing.assert_close(state[0, 0], expected)
    torch.testing.assert_close(progress, torch.full((1, 1), 0.5))
    assert metrics["spherical_interpolation"].all()


def test_x_prediction_flow_rejects_unknown_interpolation() -> None:
    state = torch.ones(1, 1, 2)
    with pytest.raises(ValueError, match="linear or spherical"):
        x_prediction_flow_step(
            state,
            state,
            state,
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            interpolation="cubic",
        )


def test_x_prediction_alignment_loss_uses_clean_expected_embedding() -> None:
    embedding = torch.eye(4)
    labels = torch.tensor([[1, 2, -100]])
    perfect_logits = torch.full((1, 3, 4), -30.0)
    perfect_logits[0, 0, 1] = 30.0
    perfect_logits[0, 1, 2] = 30.0
    perfect_logits[0, 2, 0] = 30.0

    perfect, metrics = x_prediction_alignment_loss(
        perfect_logits,
        labels,
        embedding,
        excluded_token_ids=(3,),
    )
    wrong_logits = perfect_logits.clone()
    wrong_logits[0, 0, 1] = -30.0
    wrong_logits[0, 0, 2] = 30.0
    wrong, _ = x_prediction_alignment_loss(
        wrong_logits,
        labels,
        embedding,
        excluded_token_ids=(3,),
    )

    assert perfect.item() < 1e-10
    assert wrong > perfect
    assert metrics["x_prediction_alignment_valid_fraction"].item() == pytest.approx(2 / 3)


def test_xflow_policy_features_and_zero_initialized_beta_head() -> None:
    logits = torch.tensor([[[0.0, 4.0, 3.0, 2.0, 1.0, -2.0], [0.0, 1.0, 2.0, 3.0, 4.0, -2.0]]])
    progress = torch.tensor([[0.25, 0.75]])
    features = xflow_policy_features(
        logits,
        progress,
        0.5,
        mask_token_id=5,
    )
    assert features.shape == (1, 2, 8)
    torch.testing.assert_close(features[..., 6], progress)
    torch.testing.assert_close(features[..., 7], torch.full_like(progress, 0.5))
    assert (features[..., :4].diff(dim=-1) <= 0).all()

    policy = XFlowStepPolicy(hidden_dim=16)
    alpha, beta, mean, concentration = policy(features)
    torch.testing.assert_close(mean, torch.full_like(mean, 0.5))
    torch.testing.assert_close(concentration, torch.full_like(concentration, 11.0))
    torch.testing.assert_close(alpha, beta)


def test_xflow_logscale_action_and_override_drive_exact_progress() -> None:
    latent = torch.tensor([[0.0, 0.5, 1.0]])
    steps = xflow_logscale_step_fraction(latent)
    torch.testing.assert_close(steps, torch.tensor([[1 / 256, 1 / 16, 1.0]]))
    current = torch.zeros(1, 3, 1)
    predicted = torch.ones_like(current)
    state, progress, metrics = x_prediction_flow_step(
        current,
        predicted,
        current,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        hard_commit=False,
        step_fraction_override=steps,
    )
    torch.testing.assert_close(progress, steps)
    torch.testing.assert_close(state.squeeze(-1), steps)
    torch.testing.assert_close(metrics["step_fraction"], steps)


def test_xflow_token_grpo_advantages_and_clipped_loss_are_differentiable() -> None:
    task_rewards = torch.tensor([0.0, 1.0, 0.5, 0.5])
    final_progress = torch.tensor([[0.2, 0.8], [0.8, 0.2], [0.4, 0.7], [0.4, 0.7]])
    valid = torch.tensor([[True, True]]).expand(4, -1)
    advantages, active = xflow_token_group_advantages(
        task_rewards,
        final_progress,
        valid,
        group_size=2,
        completion_weight=0.1,
    )
    assert active.tolist() == [[True, True], [False, False]]
    assert torch.equal(advantages[2:], torch.zeros_like(advantages[2:]))

    old = torch.zeros(3, 4, 2)
    current = torch.zeros_like(old, requires_grad=True)
    loss, metrics = xflow_clipped_policy_loss(
        current,
        old,
        advantages,
        valid,
    )
    loss.backward()
    assert current.grad is not None
    assert torch.isfinite(current.grad).all()
    assert metrics["xflow_policy_ratio"].item() == pytest.approx(1.0)


def test_xflow_policy_checkpoint_round_trip(tmp_path) -> None:
    policy = XFlowStepPolicy(hidden_dim=16)
    path = tmp_path / "policy.pt"
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "policy_config": {
                "input_dim": 8,
                "hidden_dim": 16,
                "minimum_concentration": 2.0,
                "maximum_concentration": 20.0,
            },
            "source_checkpoint_sha256": "abc",
            "feature_schema": ["feature"],
            "policy_semantics": "test",
        },
        path,
    )
    loaded, payload = load_xflow_step_policy_checkpoint(path)
    assert payload["source_checkpoint_sha256"] == "abc"
    assert not loaded.training
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
    for expected, actual in zip(policy.parameters(), loaded.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)


def test_tau_budget_commit_mask_caps_cumulative_uncertainty() -> None:
    confidence = torch.tensor([[0.99, 0.96, 0.94, 0.91, 0.50], [0.89, 0.70, 0.10, 0.20, 0.30]])
    eligible = torch.tensor([[True, True, True, True, True], [True, True, False, False, False]])

    committed = tau_budget_commit_mask(
        confidence,
        eligible,
        threshold=0.9,
        budget_multiplier=1.0,
    )

    # 0.01 + 0.04 = 0.05 fits; adding 0.06 would exceed the 0.10 budget.
    assert committed[0].tolist() == [True, True, False, False, False]
    # With no above-threshold candidate, the best eligible cell breaks stall.
    assert committed[1].tolist() == [True, False, False, False, False]
    selected_risk = ((1 - confidence) * committed).sum(dim=1)
    assert selected_risk[0] <= 0.1


def test_tau_budget_commit_mask_is_label_free_and_handles_empty_rows() -> None:
    confidence = torch.tensor([[0.99, 0.98], [0.95, 0.94]])
    eligible = torch.tensor([[False, False], [False, True]])
    committed = tau_budget_commit_mask(
        confidence,
        eligible,
        threshold=0.9,
    )
    assert committed.tolist() == [[False, False], [False, True]]


def test_tau_budget_released_code_progress_floor_can_exceed_risk_prefix() -> None:
    confidence = torch.tensor([[0.99, 0.89, 0.80, 0.70]])
    eligible = torch.ones_like(confidence, dtype=torch.bool)
    strict = tau_budget_commit_mask(
        confidence,
        eligible,
        threshold=0.9,
    )
    floored = tau_budget_commit_mask(
        confidence,
        eligible,
        threshold=0.9,
        minimum_commit_count=torch.tensor([3]),
    )
    assert strict.tolist() == [[True, False, False, False]]
    assert floored.tolist() == [[True, True, True, False]]


def test_tau_budget_commit_mask_rejects_invalid_policy_parameters() -> None:
    confidence = torch.tensor([[0.9]])
    eligible = torch.tensor([[True]])
    with pytest.raises(ValueError, match="strictly between"):
        tau_budget_commit_mask(confidence, eligible, threshold=1.0)
    with pytest.raises(ValueError, match="at least one"):
        tau_budget_commit_mask(
            confidence,
            eligible,
            threshold=0.9,
            budget_multiplier=0.5,
        )


def test_soar_parallel_reveal_collapses_to_one_beam() -> None:
    confidence = torch.tensor(
        [[0.95, 0.91, 0.80, 0.99], [0.90, 0.89, 0.88, 0.10]]
    )
    eligible = torch.tensor(
        [[True, True, True, False], [True, True, True, True]]
    )

    actions = soar_commit_branches(
        confidence,
        eligible,
        threshold=0.9,
        beam_width=2,
    )

    assert actions.parallel_mode.tolist() == [True, False]
    assert actions.active_branches.tolist() == [[True, False], [True, True]]
    assert actions.commit_masks[0].tolist() == [
        [True, True, False, False],
        [False, False, False, False],
    ]
    # Strict thresholding sends the second row to the top-K singleton branch.
    assert actions.commit_masks[1].tolist() == [
        [True, False, False, False],
        [False, True, False, False],
    ]
    torch.testing.assert_close(actions.confidence_sum[0], torch.tensor([1.86, 0.0]))
    assert actions.commit_count.tolist() == [[2, 0], [1, 1]]


def test_soar_fallback_respects_eligibility_ties_and_short_rows() -> None:
    confidence = torch.tensor(
        [[0.70, 0.80, 0.80], [0.99, 0.10, 0.20], [0.40, 0.30, 0.20]]
    )
    eligible = torch.tensor(
        [[True, True, True], [False, False, False], [False, True, False]]
    )

    actions = soar_commit_branches(
        confidence,
        eligible,
        threshold=0.9,
        beam_width=4,
    )

    # Equal confidence uses stable raster order; a beam wider than the grid is
    # represented by inactive trailing slots rather than an indexing error.
    assert actions.commit_masks[0, 0].tolist() == [False, True, False]
    assert actions.commit_masks[0, 1].tolist() == [False, False, True]
    assert actions.commit_masks[0, 2].tolist() == [True, False, False]
    assert not bool(actions.active_branches[0, 3])
    assert not bool(actions.active_branches[1].any())
    assert actions.commit_masks[2, 0].tolist() == [False, True, False]
    assert actions.active_branches[2].tolist() == [True, False, False, False]
    torch.testing.assert_close(actions.confidence_sum[2], torch.tensor([0.30, 0.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    ("confidence", "eligible", "threshold", "beam_width", "message"),
    [
        (torch.empty(1, 0), torch.empty(1, 0, dtype=torch.bool), 0.9, 2, "at least one cell"),
        (torch.tensor([[1.1]]), torch.tensor([[True]]), 0.9, 2, "lie in"),
        (torch.tensor([[0.5]]), torch.tensor([[True]]), 1.0, 2, "strictly between"),
        (torch.tensor([[0.5]]), torch.tensor([[True]]), 0.9, 0, "positive integer"),
    ],
)
def test_soar_commit_branches_rejects_invalid_inputs(
    confidence: torch.Tensor,
    eligible: torch.Tensor,
    threshold: float,
    beam_width: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        soar_commit_branches(
            confidence,
            eligible,
            threshold=threshold,
            beam_width=beam_width,
        )


def test_soar_beam_pruning_collapses_after_best_parallel_candidate() -> None:
    branches = soar_commit_branches(
        torch.tensor([[0.95, 0.91, 0.10], [0.89, 0.88, 0.10]]),
        torch.ones(2, 3, dtype=torch.bool),
        threshold=0.9,
        beam_width=2,
    )

    selection = soar_prune_beam_candidates(
        torch.tensor([[0.90, 0.70]]),
        torch.tensor([[1, 1]]),
        torch.tensor([[True, True]]),
        branches,
    )

    assert selection.best_from_parallel.tolist() == [True]
    assert selection.next_beam_size.tolist() == [1]
    assert selection.active_beams.tolist() == [[True, False]]
    assert selection.parent_indices.tolist() == [[0, -1]]
    assert selection.branch_indices.tolist() == [[0, -1]]
    torch.testing.assert_close(selection.score_sum, torch.tensor([[1.83, 0.0]]))
    assert selection.step_count.tolist() == [[2, 0]]
    torch.testing.assert_close(selection.average_score, torch.tensor([[0.915, 0.0]]))


def test_soar_beam_pruning_restores_width_after_best_position_search() -> None:
    branches = soar_commit_branches(
        torch.tensor([[0.91, 0.20, 0.10], [0.89, 0.88, 0.10]]),
        torch.ones(2, 3, dtype=torch.bool),
        threshold=0.9,
        beam_width=2,
    )

    selection = soar_prune_beam_candidates(
        torch.tensor([[0.10, 0.90]]),
        torch.tensor([[1, 1]]),
        torch.tensor([[True, True]]),
        branches,
    )

    assert selection.best_from_parallel.tolist() == [False]
    assert selection.next_beam_size.tolist() == [2]
    assert selection.parent_indices.tolist() == [[1, 1]]
    assert selection.branch_indices.tolist() == [[0, 1]]
    torch.testing.assert_close(
        selection.average_score,
        torch.tensor([[0.895, 0.89]]),
    )


def test_soar_beam_pruning_handles_exhausted_prompts() -> None:
    branches = soar_commit_branches(
        torch.tensor([[0.8, 0.7], [0.6, 0.5]]),
        torch.ones(2, 2, dtype=torch.bool),
        threshold=0.9,
        beam_width=2,
    )
    selection = soar_prune_beam_candidates(
        torch.zeros(1, 2),
        torch.zeros(1, 2, dtype=torch.long),
        torch.zeros(1, 2, dtype=torch.bool),
        branches,
    )
    assert selection.next_beam_size.tolist() == [0]
    assert selection.parent_indices.tolist() == [[-1, -1]]
    assert selection.branch_indices.tolist() == [[-1, -1]]
    assert not bool(selection.active_beams.any())


def test_self_rewarding_smc_resamples_only_low_ess_rows_and_resets_weights() -> None:
    accepted_log_confidences = torch.tensor(
        [
            [[-0.01, float("nan")], [-10.0, float("nan")], [-10.0, float("nan")], [-10.0, float("nan")]],
            [[-1.0, float("nan")], [-1.0, float("nan")], [-1.0, float("nan")], [-1.0, float("nan")]],
        ]
    )
    accepted = torch.zeros_like(accepted_log_confidences, dtype=torch.bool)
    accepted[:, :, 0] = True
    generator = torch.Generator().manual_seed(7)

    step = self_rewarding_smc_resample_step(
        torch.zeros(2, 4),
        accepted_log_confidences,
        accepted,
        generator=generator,
    )

    assert step.resampled.tolist() == [True, False]
    assert step.effective_sample_size[0] < 2
    torch.testing.assert_close(step.effective_sample_size[1], torch.tensor(4.0))
    assert torch.equal(step.next_log_weight[0], torch.zeros(4))
    torch.testing.assert_close(step.next_log_weight[1], torch.full((4,), -1.0))
    assert step.ancestor_indices[1].tolist() == [0, 1, 2, 3]
    assert bool(((step.ancestor_indices[0] >= 0) & (step.ancestor_indices[0] < 4)).all())
    torch.testing.assert_close(step.normalized_weight.sum(dim=1), torch.ones(2))


def test_self_rewarding_smc_strict_ess_boundary_does_not_resample() -> None:
    step = self_rewarding_smc_resample_step(
        torch.zeros(1, 2),
        torch.tensor([[[-0.5], [-0.5]]]),
        torch.ones(1, 2, 1, dtype=torch.bool),
        ess_threshold_fraction=1.0,
    )
    assert step.effective_sample_size.tolist() == [2.0]
    assert step.resampled.tolist() == [False]
    assert step.ancestor_indices.tolist() == [[0, 1]]
    torch.testing.assert_close(step.next_log_weight, torch.full((1, 2), -0.5))


def test_self_rewarding_smc_final_particle_uses_complete_confidence_sum() -> None:
    log_confidences = torch.tensor(
        [
            [[-0.1, -0.2, float("nan")], [-0.05, -0.4, float("nan")], [-0.2, -0.2, float("nan")]],
            [[-1.0, -1.0, -1.0], [-0.2, -0.2, -0.2], [-0.1, -0.9, -0.1]],
        ]
    )
    committed = torch.ones_like(log_confidences, dtype=torch.bool)
    committed[0, :, 2] = False

    selected, scores = self_rewarding_smc_final_particle(log_confidences, committed)

    assert selected.tolist() == [0, 1]
    torch.testing.assert_close(
        scores,
        torch.tensor([[-0.3, -0.45, -0.4], [-3.0, -0.6, -1.1]]),
    )


@pytest.mark.parametrize(
    ("threshold", "message"),
    [(0.0, "lie in"), (1.1, "lie in"), (float("nan"), "lie in")],
)
def test_self_rewarding_smc_rejects_invalid_ess_threshold(
    threshold: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        self_rewarding_smc_resample_step(
            torch.zeros(1, 2),
            torch.zeros(1, 2, 1),
            torch.ones(1, 2, 1, dtype=torch.bool),
            ess_threshold_fraction=threshold,
        )


def test_bacd_uses_bounded_history_threshold_and_fallback() -> None:
    confidence = torch.tensor([[0.95, 0.89, 0.70], [0.80, 0.75, 0.20], [0.85, 0.65, 0.55]])
    eligible = torch.tensor([[True, True, True], [True, True, False], [True, True, True]])
    committed, thresholds = bacd_commit_mask(
        confidence,
        eligible,
        confidence_sum=torch.tensor([0.0, 0.0, 0.4]),
        confidence_count=torch.tensor([0, 0, 1]),
        lower_threshold=0.6,
        upper_threshold=0.9,
    )
    torch.testing.assert_close(thresholds, torch.tensor([0.9, 0.9, 0.6]))
    assert committed.tolist() == [
        [True, False, False],
        [True, False, False],
        [True, True, False],
    ]


def test_entropy_budget_commit_mask_selects_low_entropy_prefix() -> None:
    entropies = torch.tensor([[0.02, 0.07, 0.04, 0.01]])
    eligible = torch.tensor([[True, True, True, False]])
    committed = entropy_budget_commit_mask(entropies, eligible, budget=0.05)
    assert committed.tolist() == [[True, False, True, False]]


def test_entropy_budget_commit_mask_accepts_one_position_above_budget() -> None:
    entropies = torch.tensor([[0.2, 0.3], [0.01, 0.02]])
    eligible = torch.tensor([[True, True], [False, False]])
    committed = entropy_budget_commit_mask(entropies, eligible, budget=0.1)
    assert committed.tolist() == [[True, False], [False, False]]

    with pytest.raises(ValueError, match="positive"):
        entropy_budget_commit_mask(entropies, eligible, budget=0.0)


def test_revocable_scheduler_head_starts_as_uniform_random_policy() -> None:
    head = RevocableSchedulerHead(
        input_dim=6,
        hidden_dim=8,
        num_heads=2,
        feedforward_dim=16,
    )
    features = torch.randn(2, 4, 6)
    eligible = torch.tensor([[True, True, False, True], [False, True, True, True]])

    scores = head(features, eligible)

    torch.testing.assert_close(scores[eligible], torch.zeros(6))
    assert torch.isneginf(scores[~eligible]).all()


def test_remedi_scheduler_starts_from_stopped_confidence_log_odds() -> None:
    head = RevocableSchedulerHead(
        input_dim=7,
        hidden_dim=8,
        num_heads=2,
        feedforward_dim=16,
        prior_feature_index=6,
        prior_logit_scale=1.0,
    )
    features = torch.randn(2, 4, 7)
    quality = torch.tensor([[0.10, 0.25, 0.75, 0.90], [0.20, 0.40, 0.60, 0.80]])
    features[..., 6] = quality
    eligible = torch.tensor([[True, True, False, True], [False, True, True, True]])

    scores = head(features, eligible)

    torch.testing.assert_close(scores[eligible], torch.logit(quality)[eligible])
    assert torch.isneginf(scores[~eligible]).all()


def test_revocable_scheduler_checkpoint_is_fail_closed_and_frozen(tmp_path) -> None:
    head = RevocableSchedulerHead(
        input_dim=6,
        hidden_dim=8,
        num_heads=2,
        feedforward_dim=16,
    )
    payload = {
        "schema_version": 1,
        "feature_schema": [
            "top_token_confidence",
            "token_entropy",
            "current_mask_bit",
            "normalized_time",
            "row_coordinate",
            "column_coordinate",
        ],
        "policy_semantics": "revocable_eligible_ordered_prefix_v1",
        "source_checkpoint_sha256": "0" * 64,
        "scheduler_config": {
            "input_dim": 6,
            "hidden_dim": 8,
            "num_heads": 2,
            "num_layers": 1,
            "feedforward_dim": 16,
        },
        "scheduler_state_dict": head.state_dict(),
    }
    path = tmp_path / "scheduler.pt"
    torch.save(payload, path)

    restored, restored_payload = load_revocable_scheduler_checkpoint(path)

    assert restored_payload["source_checkpoint_sha256"] == "0" * 64
    assert not restored.training
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    for expected, actual in zip(head.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected)

    payload["policy_semantics"] = "ambiguous"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="policy semantics"):
        load_revocable_scheduler_checkpoint(path)


def test_remedi_scheduler_checkpoint_binds_the_exact_quality_head(tmp_path) -> None:
    head = RevocableSchedulerHead(
        input_dim=7,
        hidden_dim=8,
        num_heads=2,
        feedforward_dim=16,
        prior_feature_index=6,
        prior_logit_scale=1.0,
    )
    payload = {
        "schema_version": 1,
        "feature_schema": [
            "top_token_confidence",
            "token_entropy",
            "current_mask_bit",
            "normalized_time",
            "row_coordinate",
            "column_coordinate",
            "remedi_confidence_probability",
        ],
        "policy_semantics": ("revocable_eligible_ordered_prefix_with_remedi_prior_v1"),
        "source_checkpoint_sha256": "0" * 64,
        "quality_head_checkpoint_sha256": "1" * 64,
        "scheduler_config": {
            "input_dim": 7,
            "hidden_dim": 8,
            "num_heads": 2,
            "num_layers": 1,
            "feedforward_dim": 16,
            "prior_feature_index": 6,
            "prior_logit_scale": 1.0,
        },
        "scheduler_state_dict": head.state_dict(),
    }
    path = tmp_path / "remedi_scheduler.pt"
    torch.save(payload, path)

    restored, restored_payload = load_revocable_scheduler_checkpoint(path)

    assert restored.input_dim == 7
    assert restored.prior_feature_index == 6
    assert restored_payload["quality_head_checkpoint_sha256"] == "1" * 64

    payload.pop("quality_head_checkpoint_sha256")
    torch.save(payload, path)
    with pytest.raises(ValueError, match="quality-head SHA-256"):
        load_revocable_scheduler_checkpoint(path)


def test_latent_upm_scheduler_checkpoint_records_frozen_hidden_width(tmp_path) -> None:
    head = RevocableSchedulerHead(
        input_dim=12,
        hidden_dim=8,
        num_heads=2,
        feedforward_dim=16,
        feature_mode="latent_upm",
        latent_hidden_dim=8,
    )
    payload = {
        "schema_version": 1,
        "feature_schema": [
            "frozen_final_decode_hidden",
            "current_mask_bit",
            "normalized_time",
            "row_coordinate",
            "column_coordinate",
        ],
        "policy_semantics": "revocable_latent_upm_ordered_prefix_v1",
        "source_checkpoint_sha256": "0" * 64,
        "scheduler_config": {
            "input_dim": 12,
            "hidden_dim": 8,
            "num_heads": 2,
            "num_layers": 1,
            "feedforward_dim": 16,
            "feature_mode": "latent_upm",
            "latent_hidden_dim": 8,
        },
        "scheduler_state_dict": head.state_dict(),
    }
    path = tmp_path / "latent_scheduler.pt"
    torch.save(payload, path)

    restored, restored_payload = load_revocable_scheduler_checkpoint(path)

    assert restored.feature_mode == "latent_upm"
    assert restored.latent_hidden_dim == 8
    assert restored.input_dim == 12
    assert restored_payload["policy_semantics"].startswith("revocable_latent")

    payload["scheduler_config"]["input_dim"] = 11
    torch.save(payload, path)
    with pytest.raises(ValueError, match="widths are inconsistent"):
        load_revocable_scheduler_checkpoint(path)


def test_revocable_scheduler_features_are_label_free_and_detach_solver() -> None:
    logits = torch.tensor(
        [
            [[3.0, 1.0, 0.0, -1.0]] * 4,
            [[0.0, 1.0, 3.0, -1.0]] * 4,
        ],
        requires_grad=True,
    )
    state = torch.tensor([[3, 0, 3, 1], [0, 3, 2, 3]])

    features = revocable_scheduler_features(
        logits,
        state,
        mask_token_id=3,
        step_fraction=torch.tensor([0.25, 0.75]),
        grid_size=2,
    )

    assert features.shape == (2, 4, 6)
    assert not features.requires_grad
    torch.testing.assert_close(features[..., 2], state.eq(3).to(torch.float32))
    torch.testing.assert_close(features[0, :, 3], torch.full((4,), 0.25))
    torch.testing.assert_close(features[1, :, 3], torch.full((4,), 0.75))
    torch.testing.assert_close(features[0, :, 4], torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    torch.testing.assert_close(features[0, :, 5], torch.tensor([-1.0, 1.0, -1.0, 1.0]))


def test_revocable_scheduler_features_append_stopped_remedi_confidence() -> None:
    logits = torch.randn(2, 4, 5, requires_grad=True)
    state = torch.full((2, 4), 4)
    quality_logits = torch.randn(2, 4, requires_grad=True)
    quality = torch.sigmoid(quality_logits)

    features = revocable_scheduler_features(
        logits,
        state,
        mask_token_id=4,
        step_fraction=0.5,
        grid_size=2,
        quality_probabilities=quality,
    )

    assert features.shape == (2, 4, 7)
    assert not features.requires_grad
    torch.testing.assert_close(features[..., 6], quality.detach())


def test_revocable_scheduler_features_accept_frozen_final_hidden_states() -> None:
    logits = torch.randn(2, 4, 5, requires_grad=True)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    state = torch.tensor([[4, 4, 1, 2], [4, 3, 4, 2]])

    features = revocable_scheduler_features(
        logits,
        state,
        mask_token_id=4,
        step_fraction=torch.tensor([0.25, 0.75]),
        grid_size=2,
        hidden_states=hidden,
    )

    assert features.shape == (2, 4, 12)
    assert not features.requires_grad
    torch.testing.assert_close(features[..., :8], hidden.detach())
    torch.testing.assert_close(features[..., 8], state.eq(4).to(torch.float32))
    torch.testing.assert_close(features[0, :, 9], torch.full((4,), 0.25))


def test_scheduler_action_is_eligible_and_has_exact_recomputable_likelihood() -> None:
    scores = torch.tensor(
        [[0.2, 0.8, -0.1, 0.4], [0.7, -0.2, 0.1, 0.3]],
        requires_grad=True,
    )
    eligible = torch.tensor([[True, False, True, True], [True, True, False, True]])
    generator = torch.Generator().manual_seed(7)

    sampled = sample_scheduler_actions(
        scores,
        eligible,
        keep_count=2,
        generator=generator,
    )
    selected = sampled.position_order[:, :2]
    assert eligible.gather(1, selected).all()
    recomputed = scheduler_position_log_prob(
        scores,
        sampled.position_order,
        eligible,
        keep_count=2,
    )
    torch.testing.assert_close(sampled.position_log_prob, recomputed.detach())
    (-recomputed.mean()).backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()


def test_scheduler_marginalizes_order_when_every_eligible_cell_is_kept() -> None:
    scores = torch.tensor([[0.2, 0.8, -0.1, 0.4]], requires_grad=True)
    eligible = torch.tensor([[True, False, True, True]])
    order = torch.tensor([[3, 0, 2, 1]])

    log_prob = scheduler_position_log_prob(
        scores,
        order,
        eligible,
        keep_count=3,
    )

    torch.testing.assert_close(log_prob, torch.zeros(1))
    assert not log_prob.requires_grad


def test_scheduler_supports_per_example_keep_counts() -> None:
    scores = torch.tensor(
        [[0.2, 0.8, -0.1, 0.4], [0.7, -0.2, 0.1, 0.3]],
        requires_grad=True,
    )
    eligible = torch.tensor([[True, True, False, False], [True, True, True, False]])
    order = torch.tensor([[0, 1, 2, 3], [2, 0, 1, 3]])
    keep_counts = torch.tensor([1, 2])

    log_prob = scheduler_position_log_prob(
        scores,
        order,
        eligible,
        keep_count=keep_counts,
    )

    expected_first = scores[0, 0] - torch.logsumexp(scores[0, :2], dim=0)
    expected_second = (
        scores[1, 2] - torch.logsumexp(scores[1, :3], dim=0) + scores[1, 0] - torch.logsumexp(scores[1, :2], dim=0)
    ) / 2
    torch.testing.assert_close(
        log_prob,
        torch.stack((expected_first, expected_second)),
    )
    (-log_prob.mean()).backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()

    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    next_state = apply_position_action(
        tokens,
        order,
        keep_count=keep_counts,
        mask_token_id=9,
    )
    assert next_state.tolist() == [[1, 9, 9, 9], [5, 9, 7, 9]]


def test_scheduler_can_return_unnormalized_prefix_log_probability() -> None:
    scores = torch.tensor([[0.4, -0.2, 0.8, 0.1]])
    eligible = torch.tensor([[True, True, True, False]])
    order = torch.tensor([[2, 0, 1, 3]])

    mean_log_prob = scheduler_position_log_prob(
        scores,
        order,
        eligible,
        keep_count=2,
    )
    trajectory_log_prob = scheduler_position_log_prob(
        scores,
        order,
        eligible,
        keep_count=2,
        normalize_by_keep_count=False,
    )

    torch.testing.assert_close(trajectory_log_prob, 2 * mean_log_prob)


def test_self_reset_selector_localizes_uncertain_revising_boundary() -> None:
    confidence = torch.tensor(
        [
            [[0.80, 0.80], [0.80, 0.80]],
            [[0.75, 0.75], [0.45, 0.45]],
            [[0.30, 0.30], [0.70, 0.70]],
            [[0.90, 0.90], [0.90, 0.90]],
        ]
    )
    entropy = torch.tensor(
        [
            [[0.1, 0.1], [0.1, 0.1]],
            [[0.2, 0.2], [0.8, 0.8]],
            [[0.9, 0.9], [0.2, 0.2]],
            [[0.1, 0.1], [0.1, 0.1]],
        ]
    )
    changed = torch.zeros_like(confidence, dtype=torch.bool)
    changed[2, 0] = True
    changed[1, 1] = True
    eligible = torch.ones_like(changed)

    selected, scores = self_reset_boundary_scores(
        confidence,
        entropy,
        changed,
        eligible,
    )

    assert selected.tolist() == [2, 1]
    assert torch.isneginf(scores[0]).all()
    assert torch.isneginf(scores[-1]).all()


def test_scheduler_policy_gradient_cannot_reach_frozen_drm_logits() -> None:
    logits = torch.randn(4, 4, 5, requires_grad=True)
    state = torch.full((4, 4), 4)
    features = revocable_scheduler_features(
        logits,
        state,
        mask_token_id=4,
        step_fraction=0.5,
        grid_size=2,
    )
    eligible = torch.ones(4, 4, dtype=torch.bool)
    head = RevocableSchedulerHead(
        input_dim=6,
        hidden_dim=8,
        num_heads=2,
        feedforward_dim=16,
    )
    scores = head(features, eligible)
    sampled = sample_scheduler_actions(
        scores,
        eligible,
        keep_count=2,
        generator=torch.Generator().manual_seed(11),
    )
    log_prob = scheduler_position_log_prob(
        scores,
        sampled.position_order,
        eligible,
        keep_count=2,
    )
    advantages = torch.tensor([-1.0, 1.0, -0.5, 0.5])
    loss = -(advantages * log_prob).mean()
    loss.backward()

    assert logits.grad is None
    gradients = [parameter.grad for parameter in head.parameters()]
    assert any(gradient is not None and torch.count_nonzero(gradient) for gradient in gradients)
    assert all(gradient is None or torch.isfinite(gradient).all() for gradient in gradients)


def test_terminal_energy_head_starts_with_uniform_energy() -> None:
    head = TerminalEnergyHead(input_dim=7, hidden_dim=5)
    energies = head(torch.randn(6, 7))

    assert energies.requires_grad
    torch.testing.assert_close(energies, torch.zeros_like(energies))


def test_pairwise_energy_ranking_uses_all_strict_pairs_and_orders_energy() -> None:
    energies = torch.zeros(4, requires_grad=True)
    rewards = torch.tensor([3.0, 1.0, 1.0, 0.0])
    loss, metrics = strict_pairwise_energy_ranking_loss(
        energies,
        rewards,
        group_size=4,
    )
    loss.backward()

    torch.testing.assert_close(loss.detach(), torch.tensor(math.log(2.0)))
    assert metrics["energy_pair_count"].item() == 5
    assert metrics["energy_ranking_accuracy"].item() == 0
    # Gradient descent lowers the best sample's energy and raises the worst.
    assert energies.grad is not None
    assert energies.grad[0] > 0
    assert energies.grad[3] < 0
    torch.testing.assert_close(energies.grad[1], energies.grad[2])


def test_pairwise_energy_ranking_tied_group_has_zero_loss_and_gradient() -> None:
    energies = torch.randn(4, requires_grad=True)
    loss, metrics = strict_pairwise_energy_ranking_loss(
        energies,
        torch.ones(4),
        group_size=4,
    )
    loss.backward()

    assert loss.item() == 0
    assert metrics["energy_pair_count"].item() == 0
    torch.testing.assert_close(energies.grad, torch.zeros_like(energies))


def test_energy_weights_are_group_normalized_clipped_and_report_ess() -> None:
    energies = torch.tensor([0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0])
    weights, metrics = clipped_self_normalized_energy_weights(
        energies,
        group_size=4,
        temperature=1.0,
        clip_factor=2.0,
    )
    grouped = weights.reshape(2, 4)

    torch.testing.assert_close(grouped.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(grouped[0], torch.full((4,), 0.25))
    assert grouped[1, 0] > grouped[1, 1]
    raw = torch.softmax(-energies[4:], dim=0)
    expected = raw.clamp_max(0.5)
    expected = expected / expected.sum()
    torch.testing.assert_close(grouped[1], expected)
    assert grouped[1, 0] < raw[0]
    assert 1 <= metrics["energy_weight_ess"] <= 4
    assert metrics["energy_weight_clipped_fraction"] > 0


def test_weighted_masked_diffusion_alignment_matches_weighted_nll_at_zero_kl() -> None:
    logits = torch.tensor(
        [
            [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0]],
            [[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]],
        ],
        requires_grad=True,
    )
    policy = logits.log_softmax(dim=-1)
    reference = policy.detach().clone()
    targets = torch.tensor([[0, 1], [1, 2]])
    active = torch.ones_like(targets, dtype=torch.bool)
    weights = torch.tensor([0.75, 0.25])

    loss, metrics = weighted_masked_diffusion_alignment_loss(
        policy,
        reference,
        targets,
        active,
        weights,
        group_size=2,
        kl_coefficient=0.5,
    )
    chosen = policy.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    expected = (weights * -chosen.mean(dim=1)).sum()
    torch.testing.assert_close(loss.detach(), expected.detach())
    torch.testing.assert_close(metrics["dga_weighted_masked_kl"], torch.tensor(0.0))
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad)


def test_uniform_dga_weights_match_batch_mean_across_multiple_groups() -> None:
    logits = torch.tensor(
        [
            [[3.0, 0.0]],
            [[2.0, 1.0]],
            [[1.0, 2.0]],
            [[0.0, 3.0]],
        ],
        requires_grad=True,
    )
    policy = logits.log_softmax(dim=-1)
    targets = torch.tensor([[0], [0], [0], [0]])
    active = torch.ones_like(targets, dtype=torch.bool)
    weights = torch.full((4,), 0.5)

    loss, _metrics = weighted_masked_diffusion_alignment_loss(
        policy,
        policy.detach(),
        targets,
        active,
        weights,
        group_size=2,
        kl_coefficient=0.0,
    )
    expected = -policy[:, 0, 0].mean()

    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_dga_masked_kl_is_current_policy_to_frozen_reference() -> None:
    policy_probabilities = torch.tensor([[[0.8, 0.2]], [[0.6, 0.4]]], dtype=torch.float32)
    reference_probabilities = torch.tensor([[[0.5, 0.5]], [[0.3, 0.7]]], dtype=torch.float32)
    policy_log_probs = policy_probabilities.log().requires_grad_()
    reference_log_probs = reference_probabilities.log()
    targets = torch.tensor([[0], [1]])
    active = torch.ones_like(targets, dtype=torch.bool)
    weights = torch.tensor([0.5, 0.5])

    loss, metrics = weighted_masked_diffusion_alignment_loss(
        policy_log_probs,
        reference_log_probs,
        targets,
        active,
        weights,
        group_size=2,
        kl_coefficient=1.0,
    )
    forward_kl = (
        (policy_probabilities * (policy_probabilities.log() - reference_probabilities.log())).sum(dim=-1).squeeze(-1)
    )
    reverse_kl = (
        (reference_probabilities * (reference_probabilities.log() - policy_probabilities.log())).sum(dim=-1).squeeze(-1)
    )
    expected_nll = torch.tensor([-math.log(0.8), -math.log(0.4)], dtype=torch.float32)
    expected = (weights * (expected_nll + forward_kl)).sum()

    torch.testing.assert_close(loss.detach(), expected)
    torch.testing.assert_close(
        metrics["dga_weighted_masked_kl"],
        (weights * forward_kl).sum(),
    )
    assert not torch.isclose(
        metrics["dga_weighted_masked_kl"],
        (weights * reverse_kl).sum(),
    )


def test_categorical_temporal_consistency_is_zero_for_matching_posteriors() -> None:
    student = torch.tensor([[[0.0, 2.0, -1.0], [1.0, 0.0, -1.0]]], requires_grad=True)
    teacher = student.detach().clone().requires_grad_(True)
    noisier = torch.tensor([[True, True]])
    cleaner = torch.tensor([[True, False]])
    valid_cells = torch.ones_like(noisier)
    valid_tokens = torch.tensor([False, True, True])

    loss, metrics = categorical_temporal_consistency_loss(
        student,
        teacher,
        noisier,
        cleaner,
        valid_cells,
        valid_tokens,
    )
    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-7, rtol=0)
    torch.testing.assert_close(
        metrics["temporal_consistency_active_cell_fraction"],
        torch.tensor(0.5),
    )
    loss.backward()
    assert student.grad is not None
    assert teacher.grad is None


def test_categorical_temporal_consistency_pulls_noisy_student_to_teacher() -> None:
    student = torch.tensor([[[0.0, 0.0, 0.0]]], requires_grad=True)
    teacher = torch.tensor([[[0.0, 4.0, -4.0]]], requires_grad=True)
    active = torch.ones(1, 1, dtype=torch.bool)
    valid_tokens = torch.tensor([False, True, True])

    loss, _ = categorical_temporal_consistency_loss(
        student,
        teacher,
        active,
        active,
        active,
        valid_tokens,
    )
    loss.backward()

    assert loss > 0
    assert student.grad is not None
    assert student.grad[0, 0, 1] < 0
    assert student.grad[0, 0, 2] > 0
    assert student.grad[0, 0, 0] == 0
    assert teacher.grad is None


def test_categorical_temporal_consistency_ignores_newly_revealed_cells() -> None:
    student = torch.zeros(1, 2, 3, requires_grad=True)
    teacher = torch.tensor([[[0.0, 4.0, -4.0], [0.0, -4.0, 4.0]]])
    noisier = torch.tensor([[True, True]])
    cleaner = torch.tensor([[True, False]])

    loss, _ = categorical_temporal_consistency_loss(
        student,
        teacher,
        noisier,
        cleaner,
        torch.ones_like(noisier),
        torch.tensor([False, True, True]),
    )
    loss.backward()

    assert student.grad is not None
    assert torch.count_nonzero(student.grad[0, 0]) > 0
    assert torch.count_nonzero(student.grad[0, 1]) == 0


def test_categorical_temporal_consistency_requires_nested_masks() -> None:
    logits = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="subset"):
        categorical_temporal_consistency_loss(
            logits,
            logits,
            torch.tensor([[True, False]]),
            torch.tensor([[True, True]]),
            torch.ones(1, 2, dtype=torch.bool),
            torch.tensor([False, True, True]),
        )


def test_signed_categorical_grow_pulls_good_and_pushes_bad_completions() -> None:
    logits = torch.zeros(2, 1, 3, requires_grad=True)
    policy = logits.log_softmax(dim=-1)
    targets = torch.tensor([[0], [0]])
    active = torch.ones_like(targets, dtype=torch.bool)
    advantages = torch.tensor([1.0, -1.0])

    loss, metrics = signed_advantage_masked_diffusion_loss(
        policy,
        policy.detach(),
        targets,
        active,
        advantages,
        reference_kl_coefficient=0.025,
    )
    torch.testing.assert_close(loss.detach(), torch.tensor(0.0))
    torch.testing.assert_close(metrics["grow_reference_kl"], torch.tensor(0.0))
    loss.backward()

    assert logits.grad is not None
    assert logits.grad[0, 0, 0] < 0  # increase probability of good completion
    assert logits.grad[1, 0, 0] > 0  # decrease probability of bad completion
    torch.testing.assert_close(metrics["grow_advantage_mean"], torch.tensor(0.0))
    torch.testing.assert_close(metrics["grow_advantage_abs_mean"], torch.tensor(1.0))


def test_categorical_grow_reference_anchor_penalizes_policy_drift() -> None:
    policy_probabilities = torch.tensor([[[0.8, 0.2]], [[0.6, 0.4]]])
    reference_probabilities = torch.tensor([[[0.5, 0.5]], [[0.3, 0.7]]])
    loss, metrics = signed_advantage_masked_diffusion_loss(
        policy_probabilities.log(),
        reference_probabilities.log(),
        torch.tensor([[0], [1]]),
        torch.ones(2, 1, dtype=torch.bool),
        torch.zeros(2),
        reference_kl_coefficient=1.0,
    )
    expected = (policy_probabilities * (policy_probabilities.log() - reference_probabilities.log())).sum(dim=-1).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["grow_reference_kl"], expected)


def test_discrete_tilt_matching_pulls_good_and_pushes_bad_completions() -> None:
    logits = torch.zeros(2, 1, 3, requires_grad=True)
    reference = torch.zeros_like(logits).log_softmax(dim=-1)
    targets = torch.tensor([[0], [0]])
    active = torch.ones_like(targets, dtype=torch.bool)

    loss, metrics = discrete_tilt_matching_loss(
        logits.log_softmax(dim=-1),
        reference,
        targets,
        active,
        torch.tensor([1.0, 0.0]),
        group_size=2,
        tilt_increment=1.0,
    )
    loss.backward()

    assert logits.grad is not None
    assert logits.grad[0, 0, 0] < 0
    assert logits.grad[1, 0, 0] > 0
    torch.testing.assert_close(metrics["dtm_forward_kl"], torch.tensor(0.0))
    torch.testing.assert_close(metrics["dtm_reverse_kl"], torch.tensor(0.0))
    torch.testing.assert_close(
        metrics["dtm_forward_kl"], metrics["dtm_reverse_kl"]
    )
    assert metrics["dtm_weight_std"] > 0


def test_discrete_tilt_matching_is_invariant_to_group_reward_shift() -> None:
    def gradient(rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.tensor([[[0.3, -0.2]], [[-0.1, 0.4]]], requires_grad=True)
        reference = torch.zeros_like(logits).log_softmax(dim=-1)
        loss, _ = discrete_tilt_matching_loss(
            logits.log_softmax(dim=-1),
            reference,
            torch.tensor([[0], [1]]),
            torch.ones(2, 1, dtype=torch.bool),
            rewards,
            group_size=2,
            tilt_increment=0.5,
        )
        loss.backward()
        assert logits.grad is not None
        return loss.detach(), logits.grad.detach()

    first_loss, first_gradient = gradient(torch.tensor([1.0, -1.0]))
    shifted_loss, shifted_gradient = gradient(torch.tensor([11.0, 9.0]))
    torch.testing.assert_close(first_loss, shifted_loss)
    torch.testing.assert_close(first_gradient, shifted_gradient)


def test_rspo_matches_advantage_update_then_reverses_after_overshoot() -> None:
    advantages = torch.tensor([1.0, -1.0])
    initial = torch.zeros(2, requires_grad=True)
    loss, metrics = relative_score_policy_loss(
        initial,
        torch.zeros(2),
        advantages,
        group_size=2,
        feedback_scale=0.01,
    )
    loss.backward()

    assert loss.item() == 0
    torch.testing.assert_close(initial.grad, torch.tensor([-0.5, 0.5]))
    torch.testing.assert_close(metrics["rspo_feedback"], advantages)

    overshot = torch.tensor([200.0, -200.0], requires_grad=True)
    overshot_loss, overshot_metrics = relative_score_policy_loss(
        overshot,
        torch.zeros(2),
        advantages,
        group_size=2,
        feedback_scale=0.01,
    )
    overshot_loss.backward()

    torch.testing.assert_close(overshot.grad, torch.tensor([0.5, -0.5]))
    torch.testing.assert_close(overshot_metrics["rspo_feedback"], torch.tensor([-1.0, 1.0]))


def test_softmax_trajectory_matching_is_zero_at_boltzmann_equilibrium() -> None:
    rewards = torch.tensor([0.0, 1.0, -1.0, 0.5])
    path_scores = 2.0 * rewards + torch.tensor([7.0, 7.0, -3.0, -3.0])
    advantages, metrics = softmax_trajectory_matching_advantages(
        rewards,
        path_scores,
        group_size=2,
        beta=2.0,
    )
    torch.testing.assert_close(
        advantages,
        torch.zeros_like(advantages),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        metrics["tmpo_forward_kl"],
        torch.zeros(2),
        atol=1e-6,
        rtol=0,
    )


def test_softmax_trajectory_matching_promotes_undercovered_reward_mass() -> None:
    rewards = torch.tensor([0.0, 1.0])
    behavior_scores = torch.tensor([0.0, -4.0])
    advantages, metrics = softmax_trajectory_matching_advantages(
        rewards,
        behavior_scores,
        group_size=2,
        beta=1.0,
    )
    assert advantages[1] > 0
    assert advantages[0] < 0
    assert metrics["tmpo_target_mass"][1] > metrics["tmpo_policy_mass"][1]
    assert metrics["tmpo_forward_kl"].item() > 0

    current_scores = behavior_scores.clone().requires_grad_(True)
    loss = on_policy_trajectory_matching_loss(current_scores, advantages)
    loss.backward()
    assert current_scores.grad is not None
    assert current_scores.grad[1] < 0  # gradient descent increases its log-score
    assert current_scores.grad[0] > 0


def test_tree_bottom_up_advantages_are_causal_and_telescope() -> None:
    rewards = torch.tensor([2.0, 0.0, 0.0, 0.0])
    advantages, metrics = tree_bottom_up_advantages(
        rewards,
        branching_factor=2,
        depth=2,
    )
    expected = torch.tensor(
        [
            [0.5, 0.5, -0.5, -0.5],
            [1.0, -1.0, 0.0, 0.0],
        ]
    )
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(
        advantages.sum(dim=0),
        rewards - rewards.mean(),
    )
    torch.testing.assert_close(metrics["tree_centered_leaf_reward"], rewards - rewards.mean())


def test_tree_bottom_up_advantages_keep_prompt_trees_independent() -> None:
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    advantages, _ = tree_bottom_up_advantages(
        rewards,
        branching_factor=2,
        depth=2,
    )
    assert torch.equal(advantages[:, 4:], torch.zeros(2, 4))


def test_tree_descendant_means_align_leaf_coefficients_to_edges() -> None:
    rows = tree_descendant_means(
        torch.tensor([1.0, 3.0, 5.0, 7.0]),
        branching_factor=2,
        depth=2,
    )
    torch.testing.assert_close(rows[0], torch.tensor([2.0, 6.0]))
    torch.testing.assert_close(rows[1], torch.tensor([1.0, 3.0, 5.0, 7.0]))


def test_trajectory_flow_balance_matches_centered_reward_tilt() -> None:
    current = torch.zeros(6, requires_grad=True)
    reference = torch.zeros(6)
    rewards = torch.tensor([1.0, 0.0, 0.0, 2.0, 2.0, 2.0])
    log_z = torch.zeros(6, requires_grad=True)

    loss, metrics = trajectory_flow_balance_loss(
        current,
        reference,
        rewards,
        log_z,
        group_size=3,
        beta=1.0,
    )
    loss.backward()

    centered = torch.tensor([2 / 3, -1 / 3, -1 / 3, 0.0, 0.0, 0.0])
    torch.testing.assert_close(group_centered_rewards(rewards, group_size=3), centered)
    torch.testing.assert_close(metrics["trafl_residual"], -centered)
    torch.testing.assert_close(loss, centered.square().mean())
    torch.testing.assert_close(current.grad, -2 * centered / 6)
    torch.testing.assert_close(log_z.grad, -2 * centered / 6)


def test_trajectory_flow_normalizer_starts_at_zero_and_learns() -> None:
    head = TrajectoryFlowNormalizer(5, hidden_dim=7)
    features = torch.randn(4, 5)
    output = head(features)

    torch.testing.assert_close(output, torch.zeros(4))
    output.sum().backward()
    assert head.network[-1].weight.grad is not None
    assert head.network[-1].weight.grad.abs().sum() > 0


def test_antithetic_completion_masks_are_nonempty_complements() -> None:
    eligible = torch.tensor(
        [
            [True, True, True, True, False],
            [False, True, False, False, False],
            [False, False, False, False, False],
        ]
    )
    masks = antithetic_completion_masks(
        eligible,
        samples=4,
        generator=torch.Generator().manual_seed(9),
    )

    assert masks.shape == (4, 3, 5)
    for first, complement in ((masks[0], masks[1]), (masks[2], masks[3])):
        assert torch.equal(first[0] | complement[0], eligible[0])
        assert not (first[0] & complement[0]).any()
        assert first[0].any() and complement[0].any()
        assert torch.equal(first[1], eligible[1])
        assert torch.equal(complement[1], eligible[1])
        assert not first[2].any() and not complement[2].any()


def test_pairwise_dpo_uses_every_strict_preference_and_guides_extremes() -> None:
    current = torch.zeros(6, requires_grad=True)
    reference = torch.zeros(6)
    rewards = torch.tensor([3.0, 2.0, 1.0, 4.0, 4.0, 4.0])

    loss, metrics = group_pairwise_dpo_loss(
        current,
        reference,
        rewards,
        group_size=3,
        beta=0.1,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(math.log(2.0)))
    torch.testing.assert_close(
        current.grad,
        torch.tensor([-1 / 30, 0.0, 1 / 30, 0.0, 0.0, 0.0]),
    )
    assert metrics["dpo_pair_count"].item() == 3
    assert metrics["dpo_active_groups"].tolist() == [True, False]
    torch.testing.assert_close(
        metrics["dpo_reward_gap"].mean(),
        torch.tensor(4 / 3),
    )


def test_pairwise_dpo_tied_groups_have_zero_loss_and_gradient() -> None:
    current = torch.tensor([0.2, -0.1], requires_grad=True)
    loss, metrics = group_pairwise_dpo_loss(
        current,
        torch.zeros(2),
        torch.ones(2),
        group_size=2,
        beta=0.1,
    )
    loss.backward()

    assert loss.item() == 0
    torch.testing.assert_close(current.grad, torch.zeros(2))
    assert metrics["dpo_pair_count"].item() == 0
    assert metrics["dpo_active_groups"].tolist() == [False]


def test_tlc_sequence_score_is_shift_invariant_and_ignores_illegal_token() -> None:
    logits = torch.tensor([[[1.0, 0.0, -1.0, -torch.inf], [0.5, 0.0, 1.5, -torch.inf]]])
    targets = torch.tensor([[0, 2]])
    active = torch.tensor([[True, True]])

    score, active_rows = centralized_sequence_score_from_log_probs(
        logits,
        targets,
        active,
    )
    shifted, shifted_active = centralized_sequence_score_from_log_probs(
        logits + torch.tensor([[[7.0], [-3.0]]]),
        targets,
        active,
    )

    torch.testing.assert_close(score, shifted)
    assert active_rows.tolist() == shifted_active.tolist() == [True]
    # Position scores: 1 - mean(1,0,-1) = 1 and
    # 1.5 - mean(.5,0,1.5) = 5/6; sequence mean is 11/12.
    torch.testing.assert_close(score, torch.tensor([11 / 12]))


def test_completion_action_log_prob_scores_only_forward_corrupted_cells() -> None:
    log_probs = torch.log_softmax(
        torch.tensor(
            [
                [[2.0, 0.0, -1.0], [0.0, 3.0, -1.0], [1.0, 0.0, 2.0]],
                [[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
            ]
        ),
        dim=-1,
    )
    targets = torch.tensor([[0, 1, 2], [2, 0, 1]])
    active = torch.tensor([[True, False, True], [False, False, False]])

    score, active_rows = completion_action_log_prob_from_log_probs(
        log_probs,
        targets,
        active,
    )

    expected = (log_probs[0, 0, 0] + log_probs[0, 2, 2]) / 2
    torch.testing.assert_close(score, torch.stack((expected, expected * 0)))
    assert active_rows.tolist() == [True, False]


def test_rldf_completion_filters_low_probability_tokens_but_keeps_current_action() -> None:
    probabilities = torch.tensor(
        [
            [[0.80, 0.10, 0.10], [0.10, 0.15, 0.75], [0.05, 0.90, 0.05]],
            [[0.10, 0.20, 0.70], [0.70, 0.20, 0.10], [0.20, 0.70, 0.10]],
        ]
    )
    targets = torch.tensor([[0, 0, 1], [0, 0, 1]])
    active = torch.tensor([[True, True, True], [False, False, False]])
    current = torch.tensor([[False, True, False], [False, False, False]])

    score, active_rows, metrics = rldf_clipped_completion_log_prob_from_log_probs(
        probabilities.log(),
        targets,
        active,
        current,
        probability_threshold=0.2,
    )

    # Positions 0 and 2 clear the threshold. Position 1 is below threshold but
    # is retained because it was decoded at this sampled boundary.
    expected = probabilities[0, torch.arange(3), targets[0]].log().mean()
    torch.testing.assert_close(score, torch.stack((expected, expected * 0)))
    assert active_rows.tolist() == [True, False]
    torch.testing.assert_close(
        metrics["rldf_probability_retained_fraction"],
        torch.tensor([2 / 3, 0.0]),
    )
    torch.testing.assert_close(
        metrics["rldf_current_action_fallback_fraction"],
        torch.tensor([1 / 3, 0.0]),
    )


def test_rldf_completion_rejects_current_actions_outside_active_state() -> None:
    with pytest.raises(ValueError, match="subset"):
        rldf_clipped_completion_log_prob_from_log_probs(
            torch.log_softmax(torch.ones(1, 2, 3), dim=-1),
            torch.zeros(1, 2, dtype=torch.long),
            torch.tensor([[True, False]]),
            torch.tensor([[False, True]]),
            probability_threshold=0.2,
        )


def test_rldf_completion_keeps_best_active_token_when_everything_is_filtered() -> None:
    probabilities = torch.tensor([[[0.10, 0.90], [0.15, 0.85]]])
    score, active_rows, metrics = rldf_clipped_completion_log_prob_from_log_probs(
        probabilities.log(),
        torch.tensor([[0, 0]]),
        torch.tensor([[True, True]]),
        torch.tensor([[False, False]]),
        probability_threshold=0.2,
    )

    torch.testing.assert_close(score, probabilities[0, 1, 0].log().reshape(1))
    assert active_rows.tolist() == [True]
    assert metrics["rldf_emergency_fallback_fraction"].tolist() == [1.0]


def test_gdsd_tlc_loss_has_symmetric_reward_guided_gradient() -> None:
    current = torch.zeros(2, requires_grad=True)
    old = torch.zeros(2)
    advantages = torch.tensor([1.0, -1.0])
    loss, metrics = gdsd_tlc_regression_loss(
        current,
        old,
        advantages,
        torch.tensor([True, True]),
        psi=0.5,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(0.25))
    torch.testing.assert_close(current.grad, torch.tensor([-0.5, 0.5]))
    torch.testing.assert_close(metrics["gdsd_target"], torch.tensor([0.5, -0.5]))


def test_gdsd_tlc_inactive_rows_are_finite_zero_loss() -> None:
    current = torch.tensor([2.0], requires_grad=True)
    loss, metrics = gdsd_tlc_regression_loss(
        current,
        torch.tensor([1.0]),
        torch.tensor([3.0]),
        torch.tensor([False]),
        psi=1.0,
    )
    loss.backward()

    assert loss.item() == 0
    assert current.grad is not None and current.grad.item() == 0
    assert not metrics["gdsd_active"].item()


def test_greedy_boundary_completion_preserves_committed_cells() -> None:
    log_probs = torch.tensor([[[0.0, 2.0, -1.0], [3.0, 0.0, -1.0], [0.0, 4.0, -1.0]]])
    state = torch.tensor([[2, 1, 2]])
    completed = greedy_boundary_completion(
        log_probs,
        state,
        mask_token_id=2,
    )
    assert torch.equal(completed, torch.tensor([[1, 1, 1]]))


def test_sampled_boundary_completion_preserves_committed_cells() -> None:
    sampled = torch.tensor([[1, 0, 0]])
    state = torch.tensor([[2, 1, 2]])
    completed = sampled_boundary_completion(
        sampled,
        state,
        mask_token_id=2,
    )
    assert torch.equal(completed, torch.tensor([[1, 1, 0]]))


def test_stepwise_effective_reward_matches_terminal_plus_delta_formula() -> None:
    terminal = torch.tensor([3.0, 1.0])
    greedy = torch.tensor([[2.0, 1.5], [3.0, 0.0]])
    effective, delta = stepwise_effective_rewards(
        terminal,
        greedy,
        coefficient=0.5,
    )
    torch.testing.assert_close(
        delta,
        torch.tensor([[1.0, -0.5], [0.0, 1.0]]),
    )
    torch.testing.assert_close(
        effective,
        torch.tensor([[3.5, 0.75], [3.0, 1.5]]),
    )


def test_turning_point_rewards_replace_good_and_bad_trend_flips() -> None:
    terminal = torch.tensor([10.0, 0.0])
    greedy = torch.tensor(
        [
            [2.0, 8.0],
            [1.0, 9.0],
            [4.0, 6.0],
        ]
    )
    effective, local, aggregated, turning = turning_point_stepwise_rewards(
        terminal,
        greedy,
        coefficient=1.0,
    )
    torch.testing.assert_close(
        local,
        torch.tensor([[-1.0, 1.0], [3.0, -3.0], [6.0, -6.0]]),
    )
    torch.testing.assert_close(
        aggregated,
        torch.tensor([[8.0, -8.0], [9.0, -9.0], [6.0, -6.0]]),
    )
    assert torch.equal(
        turning,
        torch.tensor([[False, False], [True, True], [False, False]]),
    )
    torch.testing.assert_close(
        effective,
        torch.tensor([[-1.0, 1.0], [9.0, -9.0], [6.0, -6.0]]),
    )


def test_turning_point_reward_convexly_recovers_terminal_and_optional_start() -> None:
    terminal = torch.tensor([5.0])
    greedy = torch.tensor([[1.0], [2.0]])
    effective, local, aggregated, turning = turning_point_stepwise_rewards(
        terminal,
        greedy,
        coefficient=0.25,
        include_initial_aligned=True,
    )
    assert torch.equal(turning, torch.tensor([[True], [False]]))
    torch.testing.assert_close(local, torch.tensor([[1.0], [3.0]]))
    torch.testing.assert_close(aggregated, torch.tensor([[4.0], [3.0]]))
    torch.testing.assert_close(effective, torch.tensor([[4.75], [4.50]]))

    recovered, *_ = turning_point_stepwise_rewards(
        terminal,
        greedy,
        coefficient=0.0,
    )
    torch.testing.assert_close(recovered, terminal.expand_as(greedy))

    adjacent, _, _, adjacent_turning = turning_point_stepwise_rewards(
        terminal,
        greedy,
        coefficient=1.0,
        enable_turning_points=False,
    )
    torch.testing.assert_close(adjacent, local)
    assert not adjacent_turning.any()


def test_joint_stepwise_advantages_preserve_temporal_gain_magnitude() -> None:
    gains = torch.tensor([[0.0, 2.0], [10.0, 14.0]])
    advantages, active, metrics = joint_stepwise_group_advantages(
        gains,
        prompt_count=1,
        augmentation_views=1,
        group_size=2,
    )

    expected = (gains - gains.mean()) / gains.std(correction=0)
    torch.testing.assert_close(advantages, expected)
    assert torch.equal(active, torch.tensor([[True]]))
    # Separate per-boundary normalization would force both row means to zero.
    assert advantages[0].mean() < 0
    assert advantages[1].mean() > 0
    torch.testing.assert_close(metrics["stepwise_joint_gain"], gains)
    torch.testing.assert_close(
        metrics["stepwise_joint_active_fraction"], torch.tensor(1.0)
    )
    torch.testing.assert_close(
        metrics["stepwise_joint_boundary_abs"], torch.tensor([1.0, 12.0])
    )
    assert metrics["stepwise_joint_boundary_abs_ratio"].item() == 12.0
    assert metrics["stepwise_joint_max_abs_boundary_fraction"].item() == 1.0


def test_joint_stepwise_advantages_normalize_views_independently() -> None:
    # [time, prompt * view * group], with a different additive offset per view.
    gains = torch.tensor([[0.0, 2.0, 100.0, 102.0], [4.0, 6.0, 104.0, 106.0]])
    advantages, active, _ = joint_stepwise_group_advantages(
        gains,
        prompt_count=1,
        augmentation_views=2,
        group_size=2,
    )
    shaped = advantages.reshape(2, 1, 2, 2)
    torch.testing.assert_close(shaped[:, :, 0], shaped[:, :, 1])
    assert torch.equal(active, torch.tensor([[True, True]]))


def test_joint_stepwise_advantages_zero_constant_groups_and_validate_shape() -> None:
    advantages, active, metrics = joint_stepwise_group_advantages(
        torch.ones(3, 4),
        prompt_count=1,
        augmentation_views=2,
        group_size=2,
    )
    assert not advantages.any()
    assert not active.any()
    assert metrics["stepwise_joint_active_fraction"].item() == 0
    assert metrics["stepwise_joint_boundary_abs_ratio"].item() == 1.0

    with pytest.raises(ValueError, match="expected 8"):
        joint_stepwise_group_advantages(
            torch.ones(3, 4),
            prompt_count=2,
            augmentation_views=2,
            group_size=2,
        )


def test_retained_latent_cosine_progress_uses_latest_state_as_reference() -> None:
    pooled = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 1.0], [1.0, 1.0]],
            [[0.0, 1.0], [1.0, 0.0]],
        ]
    )
    similarities, deltas = retained_latent_cosine_progress(pooled)
    root_half = 2.0**-0.5
    torch.testing.assert_close(
        similarities,
        torch.tensor([[0.0, 0.0], [root_half, root_half], [1.0, 1.0]]),
    )
    torch.testing.assert_close(
        deltas,
        torch.tensor([[root_half, root_half], [1.0 - root_half, 1.0 - root_half], [1.0 - root_half, 1.0 - root_half]]),
    )


def test_fixed_state_branches_only_fill_masked_positions() -> None:
    probabilities = torch.tensor(
        [
            [[0.0, 1.0, 0.0], [0.25, 0.75, 0.0], [1.0, 0.0, 0.0]],
            [[0.6, 0.4, 0.0], [0.0, 1.0, 0.0], [0.1, 0.9, 0.0]],
        ]
    )
    state = torch.tensor([[2, 1, 2], [0, 2, 1]])
    completions, action_mask = sample_fixed_state_branch_completions(
        probabilities.log(),
        state,
        mask_token_id=2,
        branches=3,
        generator=torch.Generator().manual_seed(17),
    )

    assert completions.shape == (2, 3, 3)
    assert torch.equal(
        action_mask,
        torch.tensor([[True, False, True], [False, True, False]]),
    )
    assert torch.equal(completions[0, :, 1], torch.ones(3, dtype=torch.long))
    assert torch.equal(completions[1, :, 0], torch.zeros(3, dtype=torch.long))
    assert torch.equal(completions[1, :, 2], torch.ones(3, dtype=torch.long))
    assert (completions != 2).all()


def test_fixed_state_action_score_excludes_committed_tokens() -> None:
    probabilities = torch.tensor(
        [
            [
                [0.8, 0.2, 0.0],
                [0.3, 0.7, 0.0],
                [0.6, 0.4, 0.0],
            ]
        ]
    )
    state = torch.tensor([[2, 1, 2]])
    branches = torch.tensor([[[0, 1, 1], [1, 1, 0]]])
    scores, action_counts = fixed_state_action_log_probs_from_log_probs(
        probabilities.log(),
        branches,
        state,
        mask_token_id=2,
    )

    expected = torch.tensor([[math.log(0.8) + math.log(0.4), math.log(0.2) + math.log(0.6)]])
    torch.testing.assert_close(scores, expected)
    assert torch.equal(action_counts, torch.tensor([2]))

    changed = branches.clone()
    changed[0, 0, 1] = 0
    with pytest.raises(ValueError, match="committed"):
        fixed_state_action_log_probs_from_log_probs(probabilities.log(), changed, state, mask_token_id=2)


def test_fixed_state_branch_advantages_are_state_local() -> None:
    advantages, active = fixed_state_branch_advantages(torch.tensor([[0.0, 1.0], [0.5, 0.5], [2.0, -1.0]]))
    torch.testing.assert_close(
        advantages,
        torch.tensor([[-0.5, 0.5], [0.0, 0.0], [1.5, -1.5]]),
    )
    assert torch.equal(active, torch.tensor([True, False, True]))


def test_path_state_features_are_label_free_finite_and_shape_stable() -> None:
    generator = torch.Generator().manual_seed(9)
    decode_latent = torch.randn(2, 5, 4, generator=generator)
    logits = torch.randn(2, 3, 5, generator=generator)
    log_probs = torch.log_softmax(logits, dim=-1)
    log_probs[:, :, 4] = -torch.inf
    state_tokens = torch.tensor([[4, 4, 4], [0, 1, 4]])

    features = path_state_features(
        decode_latent,
        log_probs,
        state_tokens,
        torch.tensor([0.8, 0.4]),
        torch.tensor([1.0, 1 / 3]),
        mask_token_id=4,
        puzzle_prefix_length=1,
    )

    assert features.shape == (2, 13)  # hidden width 4 plus nine scalars
    assert torch.isfinite(features).all()
    assert not features.requires_grad
    # An entirely masked state has neither committed-token stability nor
    # committed-token agreement.
    torch.testing.assert_close(features[0, -3:-1], torch.zeros(2))


def test_path_state_feature_pool_bank_preserves_mean_contract() -> None:
    generator = torch.Generator().manual_seed(19)
    decode_latent = torch.randn(2, 5, 4, generator=generator)
    logits = torch.randn(2, 3, 5, generator=generator)
    log_probs = torch.log_softmax(logits, dim=-1)
    log_probs[:, :, 4] = -torch.inf
    state_tokens = torch.tensor([[0, 1, 2], [0, 1, 4]])
    clocks = torch.tensor([0.8, 0.4])
    masks = torch.tensor([1.0, 1 / 3])

    mean = path_state_features(
        decode_latent,
        log_probs,
        state_tokens,
        clocks,
        masks,
        mask_token_id=4,
        puzzle_prefix_length=2,
    )
    bank = path_state_feature_pool_bank(
        decode_latent,
        log_probs,
        state_tokens,
        clocks,
        masks,
        mask_token_id=4,
        puzzle_prefix_length=2,
    )

    assert set(bank) == {
        "mean", "uncertainty", "unresolved", "instability", "confidence"
    }
    assert all(value.shape == (2, 13) for value in bank.values())
    assert all(torch.isfinite(value).all() for value in bank.values())
    assert all(not value.requires_grad for value in bank.values())
    torch.testing.assert_close(bank["mean"], mean)
    # A fully resolved row has zero unresolved-pool mass and therefore falls
    # back to mean; nonuniform confidence pooling remains distinct.
    torch.testing.assert_close(bank["unresolved"][0], mean[0])
    assert not torch.equal(bank["confidence"][0, :4], mean[0, :4])


def test_critic_gae_propagates_terminal_residual_backward() -> None:
    values = torch.tensor([[0.1], [0.2], [0.4]])
    advantages = critic_gae_advantages(
        values,
        torch.tensor([1.0]),
        gamma=1.0,
        gae_lambda=0.5,
    )
    torch.testing.assert_close(advantages[:, 0], torch.tensor([0.35, 0.5, 0.6]))


def test_monte_carlo_pass_four_credit_uses_progress_and_terminal_residual() -> None:
    values = torch.tensor([[0.20, 0.80], [0.35, 0.70], [0.50, 0.60]])
    exact = torch.tensor([1.0, 0.0])
    advantages = monte_carlo_pass_k_advantages(values, exact)

    torch.testing.assert_close(
        advantages,
        torch.tensor([[0.65, -0.70], [0.65, -0.70], [0.50, -0.60]]),
    )


def test_pass_four_calibration_maps_direct_value_back_to_pass_one() -> None:
    # q4=0.9375 is induced by q1=0.5 because 1-(1-.5)^4=.9375.
    q4 = torch.tensor(0.9375)
    logits = torch.logit(q4).expand(2, 3).clone().requires_grad_(True)
    exact = torch.tensor([1.0, 0.0, 1.0])
    loss, metrics = pass_k_monte_carlo_calibration_loss(
        logits,
        exact,
        target_k=4,
        brier_coef=1.0,
        prompt_anchor_coef=1.0,
    )

    torch.testing.assert_close(
        metrics["induced_pass_one_probability"],
        torch.full((2, 3), 0.5),
    )
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, 0].sum() < 0
    assert logits.grad[:, 1].sum() > 0


def test_zero_critic_preserves_normalized_terminal_policy_credit() -> None:
    """The convex critic blend must begin on the baseline policy gradient."""

    rewards = torch.tensor([0.0, 0.25, 0.75, 1.0, -0.2, 0.1, 0.4, 0.8])
    terminal, terminal_active = group_relative_advantages(rewards, group_size=4)
    raw = critic_gae_advantages(
        torch.zeros(4, rewards.numel()),
        rewards,
        gamma=1.0,
        gae_lambda=0.95,
    )
    scaled = normalize_terminal_gae_scale(
        raw,
        gamma=1.0,
        gae_lambda=0.95,
    )
    for boundary in scaled:
        normalized, active = group_relative_advantages(boundary, group_size=4)
        torch.testing.assert_close(normalized, terminal)
        torch.testing.assert_close(active, terminal_active)

    terminal_loss = torch.tensor(2.0, requires_grad=True)
    same_critic_loss = terminal_loss.clone()
    blended = blend_terminal_and_critic_policy_loss(
        terminal_loss,
        same_critic_loss,
        coefficient=0.1,
    )
    torch.testing.assert_close(blended, terminal_loss)


def test_zero_critic_preserves_two_view_generalized_credit() -> None:
    rewards = torch.tensor([0.0, 0.2, 0.8, 1.0, 0.1, 0.4, 0.7, 0.9])
    terminal, terminal_active, _ = generalized_view_advantages(
        rewards,
        prompt_count=1,
        augmentation_views=2,
        group_size=4,
        minimum_weight=0.5,
        consistency_weight=0.25,
    )
    raw = critic_gae_advantages(
        torch.zeros(4, rewards.numel()),
        rewards,
        gamma=1.0,
        gae_lambda=0.95,
    )
    scaled = normalize_terminal_gae_scale(
        raw,
        gamma=1.0,
        gae_lambda=0.95,
    )
    for boundary in scaled:
        normalized, active, _ = generalized_view_advantages(
            boundary,
            prompt_count=1,
            augmentation_views=2,
            group_size=4,
            minimum_weight=0.5,
            consistency_weight=0.25,
        )
        torch.testing.assert_close(normalized, terminal)
        torch.testing.assert_close(active, terminal_active)


def test_terminal_gae_scale_normalization_rejects_zero_decay() -> None:
    with pytest.raises(ValueError, match=r"gamma \* lambda"):
        normalize_terminal_gae_scale(torch.zeros(2, 4), gamma=1.0, gae_lambda=0.0)


def test_critic_policy_loss_blend_is_bounded() -> None:
    terminal = torch.tensor(2.0)
    critic = torch.tensor(6.0)
    torch.testing.assert_close(
        blend_terminal_and_critic_policy_loss(terminal, critic, coefficient=0.25),
        torch.tensor(3.0),
    )
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        blend_terminal_and_critic_policy_loss(terminal, critic, coefficient=1.1)


def test_path_state_critic_starts_as_neutral_trainable_baseline() -> None:
    critic = PathStateCritic(input_dim=13, hidden_dim=8)
    features = torch.randn(3, 2, 13)
    values = critic(features)
    torch.testing.assert_close(values, torch.zeros_like(values))
    torch.nn.functional.mse_loss(values, torch.ones_like(values)).backward()
    final_layer = critic.network[-1]
    assert final_layer.weight.grad is not None
    assert final_layer.weight.grad.abs().sum() > 0


def test_prism_quality_head_is_neutral_trainable_and_roundtrips(tmp_path) -> None:
    head = PrismQualityHead(hidden_size=12)
    hidden = torch.randn(3, 7, 12)
    logits = head(hidden)
    torch.testing.assert_close(logits, torch.zeros_like(logits))
    torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        torch.ones_like(logits),
    ).backward()
    assert head.projection.weight.grad is not None
    assert head.projection.weight.grad.abs().sum() > 0

    checkpoint = tmp_path / "prism.pt"
    torch.save(
        {
            "quality_head_state_dict": head.state_dict(),
            "quality_head_config": {"hidden_size": 12},
            "source_checkpoint_sha256": "abc",
            "quality_target": "P(x_i=y_i | y with sampled cells removed)",
        },
        checkpoint,
    )
    loaded, payload = load_prism_quality_head_checkpoint(checkpoint)
    torch.testing.assert_close(loaded(hidden), head(hidden))
    assert payload["source_checkpoint_sha256"] == "abc"
    assert not any(parameter.requires_grad for parameter in loaded.parameters())


def test_remedi_arc_corruption_uses_mask_and_guaranteed_wrong_color_noise() -> None:
    clean = torch.tensor(
        [
            [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [11, 10, 9, 8, 7, 6, 5, 4, 3, 2],
        ]
    )
    valid = torch.ones_like(clean, dtype=torch.bool)
    generator = torch.Generator().manual_seed(7)
    corruption = sample_remedi_arc_corruption(
        clean,
        valid,
        mask_token_id=12,
        timesteps=torch.tensor([0.0, 0.5]),
        replacement_scale=1.0,
        generator=generator,
    )

    assert corruption.clean_cells[0].all()
    assert not corruption.mask_cells[0].any()
    assert not corruption.incorrect_cells[0].any()
    assert corruption.mask_cells[1].any()
    assert corruption.incorrect_cells[1].any()
    assert torch.equal(
        corruption.mask_cells | corruption.incorrect_cells | corruption.clean_cells,
        valid,
    )
    assert not bool((corruption.noisy_tokens[corruption.incorrect_cells] == clean[corruption.incorrect_cells]).any())
    assert bool(
        (
            (corruption.noisy_tokens[corruption.incorrect_cells] >= 2)
            & (corruption.noisy_tokens[corruption.incorrect_cells] < 12)
        ).all()
    )
    assert bool(corruption.noisy_tokens[corruption.mask_cells].eq(12).all())


def test_remedi_confidence_targets_match_clean_wrong_and_masked_rules() -> None:
    logits = torch.zeros(1, 4, 13, requires_grad=True)
    noisy = torch.tensor([[2, 5, 12, 0]])
    clean = torch.tensor([[2, 3, 4, 0]])
    valid = torch.tensor([[True, True, True, False]])
    labels = remedi_confidence_targets(
        logits,
        noisy,
        clean,
        valid,
        mask_token_id=12,
    )

    torch.testing.assert_close(
        labels.targets,
        torch.tensor([[1.0, 0.0, 1.0 / 12.0, 0.0]]),
    )
    assert labels.clean_cells.tolist() == [[True, False, False, False]]
    assert labels.incorrect_cells.tolist() == [[False, True, False, False]]
    assert labels.mask_cells.tolist() == [[False, False, True, False]]
    assert not labels.targets.requires_grad

    confidence_logits = torch.zeros(1, 4, requires_grad=True)
    loss = remedi_confidence_bce_loss(
        confidence_logits,
        labels.targets,
        valid,
    )
    torch.testing.assert_close(loss, torch.tensor(math.log(2.0)))
    loss.backward()
    assert confidence_logits.grad is not None
    assert confidence_logits.grad[0, 3] == 0
    assert logits.grad is None


def test_backplay_arc_states_are_exactly_nested_and_ignore_padding() -> None:
    clean = torch.tensor([[1, 2, 3, 4, 0], [4, 3, 2, 1, 0]])
    valid = torch.tensor(
        [[True, True, True, True, False], [True, True, True, True, False]]
    )
    states = sample_backplay_arc_states(
        clean,
        valid,
        mask_token_id=9,
        step_size=0.25,
        later_timesteps=torch.tensor([0.25, 0.50]),
        forward_intervals=torch.tensor([0.50, 0.25]),
        generator=torch.Generator().manual_seed(20260810),
    )

    later_mask = states.later_tokens.eq(9)
    more_mask = states.more_corrupted_tokens.eq(9)
    assert not bool((later_mask & ~more_mask).any())
    assert torch.equal(states.newly_masked_cells, more_mask & ~later_mask)
    assert not bool((more_mask & ~valid).any())
    assert torch.equal(states.later_tokens[~valid], clean[~valid])
    assert torch.equal(states.more_corrupted_tokens[~valid], clean[~valid])


def test_backplay_artifacts_use_highest_confidence_new_cell_budget() -> None:
    states = BackplayArcStates(
        later_tokens=torch.tensor([[1, 2, 3, 4]]),
        more_corrupted_tokens=torch.tensor([[5, 5, 5, 4]]),
        newly_masked_cells=torch.tensor([[True, True, True, False]]),
        later_timesteps=torch.tensor([0.5]),
        more_corrupted_timesteps=torch.tensor([0.75]),
    )
    logits = torch.zeros(1, 4, 6)
    logits[0, 0, :5] = torch.tensor([2.0, 1.0, 0.0, 0.0, 0.0])
    logits[0, 1, :5] = torch.tensor([9.0, 0.0, 0.0, 0.0, 0.0])
    logits[0, 2, :5] = torch.tensor([4.0, 0.0, 0.0, 0.0, 0.0])
    artifacts = inject_backplay_arc_artifacts(
        states,
        logits,
        torch.ones(1, 4, dtype=torch.bool),
        mask_token_id=5,
        step_size=0.25,
        generator=torch.Generator().manual_seed(17),
    )

    # Four valid cells and delta=.25 gives exactly one transplanted artifact.
    assert artifacts.selected_cells.sum().item() == 1
    assert artifacts.selected_cells[0, 1]
    assert artifacts.training_tokens[0, 1] == artifacts.sampled_tokens[0, 1]
    assert torch.equal(
        artifacts.training_tokens[~artifacts.selected_cells],
        states.later_tokens[~artifacts.selected_cells],
    )


def test_backplay_rejects_a_non_nested_more_corrupted_state() -> None:
    states = BackplayArcStates(
        later_tokens=torch.tensor([[5, 1]]),
        more_corrupted_tokens=torch.tensor([[1, 5]]),
        newly_masked_cells=torch.tensor([[False, True]]),
        later_timesteps=torch.tensor([0.25]),
        more_corrupted_timesteps=torch.tensor([0.50]),
    )
    with pytest.raises(ValueError, match="preserve masks"):
        inject_backplay_arc_artifacts(
            states,
            torch.zeros(1, 2, 6),
            torch.ones(1, 2, dtype=torch.bool),
            mask_token_id=5,
            step_size=0.5,
        )


def test_gspo_surrogate_is_exactly_on_policy_at_ratio_one() -> None:
    old_log_prob = torch.tensor([-0.2, -0.7])
    new_log_prob = old_log_prob.clone().requires_grad_(True)
    advantages = torch.tensor([1.5, -0.5])

    surrogate, ratio, clipped = gspo_clipped_surrogate(
        new_log_prob,
        old_log_prob,
        advantages,
        clip_low=3e-4,
        clip_high=4e-4,
    )

    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    torch.testing.assert_close(surrogate, advantages)
    assert not clipped.any()
    surrogate.sum().backward()
    torch.testing.assert_close(new_log_prob.grad, advantages)


def test_gspo_surrogate_clips_only_reward_improving_ratio_motion() -> None:
    ratios = torch.tensor([1.2, 1.2, 0.8, 0.8])
    old_log_prob = torch.zeros(4)
    new_log_prob = ratios.log()
    advantages = torch.tensor([1.0, -1.0, 1.0, -1.0])

    surrogate, actual_ratios, clipped = gspo_clipped_surrogate(
        new_log_prob,
        old_log_prob,
        advantages,
        clip_low=0.1,
        clip_high=0.1,
    )

    torch.testing.assert_close(actual_ratios, ratios)
    torch.testing.assert_close(surrogate, torch.tensor([1.1, -1.2, 0.8, -0.9]))
    assert clipped.tolist() == [True, True, True, True]


def test_gspo_surrogate_validates_shapes_and_clipping_widths() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        gspo_clipped_surrogate(
            torch.zeros(2),
            torch.zeros(3),
            torch.zeros(2),
            clip_low=0.1,
            clip_high=0.1,
        )
    with pytest.raises(ValueError, match="lower clipping width"):
        gspo_clipped_surrogate(
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2),
            clip_low=-0.1,
            clip_high=0.1,
        )


def test_truncated_importance_surrogate_caps_only_upper_tail() -> None:
    ratios = torch.tensor([0.2, 1.0, 12.0])
    behavior = torch.zeros(3)
    current = ratios.log().requires_grad_(True)
    advantages = torch.tensor([2.0, -3.0, 4.0])

    surrogate, actual, truncated = truncated_importance_surrogate(
        current,
        behavior,
        advantages,
        maximum_ratio=10.0,
    )

    torch.testing.assert_close(actual, ratios)
    torch.testing.assert_close(surrogate, torch.tensor([0.4, -3.0, 40.0]))
    assert truncated.tolist() == [False, False, True]
    surrogate.sum().backward()
    torch.testing.assert_close(current.grad, torch.tensor([0.4, -3.0, 0.0]))


def test_truncated_importance_surrogate_validates_contract() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        truncated_importance_surrogate(
            torch.zeros(2), torch.zeros(3), torch.zeros(2), maximum_ratio=10.0
        )
    with pytest.raises(ValueError, match="exceed one"):
        truncated_importance_surrogate(
            torch.zeros(2), torch.zeros(2), torch.zeros(2), maximum_ratio=1.0
        )


def test_holder_p_zero_exactly_matches_geometric_mean_gspo() -> None:
    old = torch.tensor([[-0.7, -1.1, -0.4], [-0.2, -0.8, -1.4]])
    new = torch.tensor([[-0.6, -1.4, -0.2], [-0.4, -0.7, -1.1]])
    advantages = torch.tensor([1.25, -0.75])

    expected, expected_ratio, expected_clipped = gspo_clipped_surrogate(
        new.mean(dim=1),
        old.mean(dim=1),
        advantages,
        clip_low=0.2,
        clip_high=0.2,
    )
    actual, ratio, clipped, diagnostics = holder_clipped_surrogate(
        new,
        old,
        advantages,
        p=0.0,
        clip_low=0.2,
        clip_high=0.2,
    )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(ratio, expected_ratio)
    assert torch.equal(clipped, expected_clipped)
    torch.testing.assert_close(
        diagnostics["holder_weight_ess_fraction"], torch.tensor(1.0)
    )
    torch.testing.assert_close(
        diagnostics["holder_weight_max"], torch.tensor(1.0 / 3.0)
    )


def test_holder_p_one_is_arithmetic_mean_of_cell_ratios() -> None:
    old = torch.zeros(2, 3)
    cell_ratios = torch.tensor([[0.5, 1.0, 1.5], [0.7, 0.8, 0.9]])
    advantages = torch.tensor([1.0, 1.0])

    _surrogate, ratio, _clipped, _diagnostics = holder_clipped_surrogate(
        cell_ratios.log(),
        old,
        advantages,
        p=1.0,
        clip_low=0.9,
        clip_high=1.0,
    )

    torch.testing.assert_close(ratio, cell_ratios.mean(dim=1))


def test_positive_holder_p_concentrates_gradient_on_rising_cell_ratio() -> None:
    old = torch.zeros(1, 3)
    new = torch.tensor([[0.0, math.log(1.2), math.log(1.8)]], requires_grad=True)

    surrogate, _ratio, _clipped, diagnostics = holder_clipped_surrogate(
        new,
        old,
        torch.ones(1),
        p=2.0,
        clip_low=0.9,
        clip_high=10.0,
    )
    surrogate.sum().backward()

    assert new.grad is not None
    assert new.grad[0, 2] > new.grad[0, 1] > new.grad[0, 0]
    assert diagnostics["holder_weight_ess_fraction"] < 1
    assert diagnostics["holder_weight_max"] > 1.0 / 3.0


@pytest.mark.parametrize("p", [-2.0, 0.0, 1.0, 2.0])
def test_holder_is_exponent_invariant_at_the_on_policy_point(p: float) -> None:
    old = torch.tensor([[-0.2, -0.6, -1.0]])
    new = old.clone().requires_grad_(True)

    surrogate, ratio, clipped, diagnostics = holder_clipped_surrogate(
        new,
        old,
        torch.tensor([1.5]),
        p=p,
        clip_low=0.2,
        clip_high=0.2,
    )
    surrogate.sum().backward()

    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    assert not clipped.any()
    assert new.grad is not None
    torch.testing.assert_close(new.grad, torch.full_like(new, 0.5))
    torch.testing.assert_close(
        diagnostics["holder_cell_log_ratio_std"], torch.tensor(0.0)
    )


def test_holder_validates_shapes_exponent_and_clipping() -> None:
    with pytest.raises(ValueError, match="matching"):
        holder_clipped_surrogate(
            torch.zeros(2, 3),
            torch.zeros(2, 2),
            torch.zeros(2),
            p=0.0,
            clip_low=0.2,
            clip_high=0.2,
        )
    with pytest.raises(ValueError, match="at least one action"):
        holder_clipped_surrogate(
            torch.zeros(2, 0),
            torch.zeros(2, 0),
            torch.zeros(2),
            p=0.0,
            clip_low=0.2,
            clip_high=0.2,
        )
    with pytest.raises(ValueError, match="finite"):
        holder_clipped_surrogate(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2),
            p=float("nan"),
            clip_low=0.2,
            clip_high=0.2,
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


def test_partial_latent_action_probability_includes_all_proposals_and_pl_prefix() -> None:
    proposal_log_probs = torch.log(
        torch.tensor(
            [
                [
                    [0.8, 0.2],
                    [0.3, 0.7],
                    [0.6, 0.4],
                ]
            ]
        )
    )
    tokens = torch.tensor([[0, 1, 0]])
    order = torch.tensor([[1, 0, 2]])
    joint, proposal, position = latent_action_log_probs_from_log_probs(
        proposal_log_probs,
        tokens=tokens,
        position_order=order,
        keep_count=2,
        position_temperature=1.0,
    )

    expected_proposal = math.log(0.8) + math.log(0.7) + math.log(0.6)
    # Selection scores are the sampled probabilities [0.8, 0.7, 0.6].
    expected_position = math.log(0.7 / 2.1) + math.log(0.8 / 1.4)
    torch.testing.assert_close(proposal, torch.tensor([expected_proposal]))
    torch.testing.assert_close(position, torch.tensor([expected_position]))
    torch.testing.assert_close(joint, torch.tensor([expected_proposal + expected_position]))


def test_latent_action_probability_marginalizes_unused_randomness() -> None:
    proposal_log_probs = torch.log_softmax(torch.randn(2, 4, 3), dim=-1)
    tokens = torch.tensor([[0, 1, 2, 0], [2, 2, 1, 0]])
    order = torch.tensor([[3, 2, 1, 0], [0, 2, 3, 1]])

    null = latent_action_log_probs_from_log_probs(
        proposal_log_probs,
        tokens=tokens,
        position_order=order,
        keep_count=0,
        position_temperature=0.5,
    )
    assert all(torch.equal(component, torch.zeros(2)) for component in null)

    joint, proposal, position = latent_action_log_probs_from_log_probs(
        proposal_log_probs,
        tokens=tokens,
        position_order=order,
        keep_count=4,
        position_temperature=0.5,
    )
    sampled = proposal_log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(joint, sampled.sum(dim=1))
    torch.testing.assert_close(proposal, sampled.sum(dim=1))
    assert torch.equal(position, torch.zeros(2))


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


def test_sampled_actions_recompute_identical_normalized_likelihoods() -> None:
    generator = torch.Generator().manual_seed(20260809)
    logits = torch.randn(3, 12, 7, generator=generator)
    actions = sample_actions(
        logits,
        keep_count=5,
        mask_token_id=6,
        token_temperature=0.9,
        position_temperature=0.5,
        generator=generator,
    )
    token, position, entropy = action_log_probs(
        logits,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=actions.keep_count,
        mask_token_id=6,
        token_temperature=0.9,
        position_temperature=0.5,
    )
    torch.testing.assert_close(token, actions.token_log_prob, rtol=0, atol=0)
    torch.testing.assert_close(position, actions.position_log_prob, rtol=0, atol=0)
    torch.testing.assert_close(entropy, actions.token_entropy, rtol=0, atol=0)

    # The token term is the StepMerge likelihood over retained positions only,
    # and each component is length-normalized before forming its GSPO ratio.
    sampled = actions.token_log_probs_by_value.gather(-1, actions.tokens.unsqueeze(-1)).squeeze(-1)
    selected = actions.position_order[:, : actions.keep_count]
    expected_token = sampled.gather(1, selected).mean(dim=1)
    torch.testing.assert_close(token, expected_token, rtol=0, atol=0)
    latent = latent_action_log_probs(
        logits,
        tokens=actions.tokens,
        position_order=actions.position_order,
        keep_count=actions.keep_count,
        mask_token_id=6,
        token_temperature=0.9,
        position_temperature=0.5,
    )
    torch.testing.assert_close(latent[0], actions.latent_action_log_prob)
    torch.testing.assert_close(latent[1], actions.latent_token_proposal_log_prob)
    torch.testing.assert_close(latent[2], actions.latent_position_prefix_log_prob)


def test_complete_augmented_trajectory_score_sums_replayed_boundaries() -> None:
    generator = torch.Generator().manual_seed(250921474)
    behavior_scores = []
    replay_scores = []
    for keep_count in (3, 0, 7):
        logits = torch.randn(2, 7, 6, generator=generator)
        actions = sample_actions(
            logits,
            keep_count=keep_count,
            mask_token_id=5,
            token_temperature=0.9,
            position_temperature=0.5,
            generator=generator,
        )
        behavior_scores.append(actions.latent_action_log_prob)
        replay_scores.append(
            latent_action_log_probs(
                logits,
                tokens=actions.tokens,
                position_order=actions.position_order,
                keep_count=keep_count,
                mask_token_id=5,
                token_temperature=0.9,
                position_temperature=0.5,
            )[0]
        )

    behavior_path = sum_latent_action_trajectory_log_probs(
        torch.stack(behavior_scores)
    )
    replay_path = sum_latent_action_trajectory_log_probs(torch.stack(replay_scores))
    torch.testing.assert_close(replay_path, behavior_path, rtol=0, atol=0)
    torch.testing.assert_close(behavior_scores[1], torch.zeros(2), rtol=0, atol=0)


def test_complete_augmented_trajectory_score_rejects_missing_or_invalid_axes() -> None:
    with pytest.raises(ValueError, match="at least one boundary"):
        sum_latent_action_trajectory_log_probs(torch.empty(0, 2))
    with pytest.raises(ValueError, match="must be finite"):
        sum_latent_action_trajectory_log_probs(torch.tensor([[0.0, float("nan")]]))


def test_arc_reward_ignores_easy_padding_accuracy() -> None:
    labels = torch.full((2, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, 0:2] = torch.tensor([2, 3])
    predictions = torch.zeros(2, 900, dtype=torch.long)
    predictions[:, 0:2] = labels[:, 0:2]
    predictions[1].zero_()

    reward, metrics = arc_verifier_reward(predictions, labels)
    assert metrics["exact"].tolist() == [1.0, 0.0]
    assert metrics["cell_accuracy"].tolist() == [1.0, 0.0]
    assert reward[0] > reward[1]

def test_arc_reward_rejects_unknown_exact_mode() -> None:
    with pytest.raises(ValueError, match="exact mode"):
        arc_verifier_reward(
            torch.zeros(1, 900, dtype=torch.long),
            torch.full((1, 900), IGNORE_LABEL_ID, dtype=torch.long),
            exact_mode="unknown",
        )


def test_arc_decoded_exact_ignores_emissions_outside_evaluator_crop() -> None:
    labels = torch.full((2, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, 0:2] = torch.tensor([2, 3])
    predictions = torch.zeros(2, 900, dtype=torch.long)
    predictions[:, 0:2] = labels[:, 0:2]
    predictions[1, 30] = 4

    decoded_reward, decoded = arc_verifier_reward(predictions, labels)

    # The deployed evaluator crops the maximum top-left color rectangle. The
    # extra cell on the next row does not alter that decoded 1x2 board.
    assert decoded["content_exact_without_shape"].tolist() == [1.0, 1.0]
    assert decoded["decoded_exact"].tolist() == [1.0, 1.0]
    assert decoded["exact"].tolist() == [1.0, 1.0]
    assert decoded["dimensions"].tolist() == [1.0, 1.0]
    assert decoded["invalid_fraction"][1] > 0

    strict_reward, strict = arc_verifier_reward(
        predictions, labels, exact_mode="strict"
    )
    assert strict["exact"].tolist() == [1.0, 0.0]
    assert strict["strict_exact"].tolist() == [1.0, 0.0]
    assert decoded_reward[1] > strict_reward[1]


def test_arc_decoded_exact_ignores_noncolor_label_slots_outside_target() -> None:
    labels = torch.full((1, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[0, 0:2] = torch.tensor([2, 3])
    labels[0, 899] = 1
    predictions = torch.zeros(1, 900, dtype=torch.long)
    predictions[0, 0:2] = torch.tensor([2, 3])
    predictions[0, 899] = 4

    _, metrics = arc_verifier_reward(predictions, labels)

    assert metrics["content_exact_without_shape"].item() == 0.0
    assert metrics["decoded_exact"].item() == 1.0
    assert metrics["cell_accuracy"].item() == 1.0
    assert metrics["invalid_fraction"].item() == 0.5


def test_arc_hierarchical_reward_adds_only_decoded_exact_completion_bonus() -> None:
    labels = torch.full((2, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, 0:2] = torch.tensor([2, 3])
    predictions = torch.zeros(2, 900, dtype=torch.long)
    predictions[:, 0:2] = torch.tensor([2, 3])

    # Row 0 is evaluator-exact but not historical content-exact because the
    # non-color target marker lies outside the decoded output rectangle.
    labels[0, 899] = 1
    predictions[0, 899] = 4
    # Row 1 is content-exact but expands the evaluator crop to a wrong shape.
    predictions[1, 30:32] = torch.tensor([4, 5])

    control, control_metrics = arc_verifier_reward(
        predictions,
        labels,
        exact_mode="content_only",
    )
    hierarchical, metrics = arc_verifier_reward(
        predictions,
        labels,
        exact_mode="content_only",
        decoded_exact_bonus_weight=0.5,
    )

    assert control_metrics["decoded_exact"].tolist() == [1.0, 0.0]
    assert control_metrics["content_exact_without_shape"].tolist() == [0.0, 1.0]
    torch.testing.assert_close(hierarchical - control, torch.tensor([0.5, 0.0]))
    assert metrics["decoded_exact_bonus"].tolist() == [0.5, 0.0]

    with pytest.raises(ValueError, match="finite and nonnegative"):
        arc_verifier_reward(
            predictions,
            labels,
            decoded_exact_bonus_weight=-0.1,
        )


def test_arc_decoded_exact_rejects_emission_that_expands_evaluator_crop() -> None:
    labels = torch.full((1, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[0, 0:2] = torch.tensor([2, 3])
    predictions = torch.zeros(1, 900, dtype=torch.long)
    predictions[0, 0:2] = labels[0, 0:2]
    predictions[0, 30:32] = torch.tensor([4, 5])

    _, metrics = arc_verifier_reward(predictions, labels)

    assert metrics["content_exact_without_shape"].item() == 1.0
    assert metrics["decoded_exact"].item() == 0.0
    assert metrics["dimensions"].item() == 0.0


def test_arc_decoded_exact_matches_deployed_evaluator_crop() -> None:
    labels = torch.full((4, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, 0:2] = torch.tensor([2, 3])
    predictions = torch.zeros(4, 900, dtype=torch.long)
    predictions[:, 0:2] = labels[:, 0:2]
    predictions[1, 30] = 4  # ignored by the maximum-rectangle decoder
    predictions[2, 30:32] = torch.tensor([4, 5])  # expands to 2x2
    predictions[3, 1] = 4  # wrong content

    _, metrics = arc_verifier_reward(predictions, labels)
    safe_labels = torch.where(labels == IGNORE_LABEL_ID, 0, labels)
    expected = [
        np.array_equal(_crop(pred.numpy()), _crop(label.numpy()))
        for pred, label in zip(predictions, safe_labels)
    ]

    assert metrics["decoded_exact"].bool().tolist() == expected
    assert expected == [True, True, False, False]


def test_arc_decoded_exact_is_evaluator_faithful_after_shared_translation() -> None:
    labels = torch.full((3, 900), IGNORE_LABEL_ID, dtype=torch.long)
    label_canvas = labels.reshape(3, 30, 30)
    target = torch.tensor([[2, 3], [4, 5]])
    label_canvas[:, 5:7, 7:9] = target

    predictions = torch.zeros(3, 900, dtype=torch.long)
    pred_canvas = predictions.reshape(3, 30, 30)
    pred_canvas[:, 5:7, 7:9] = target
    pred_canvas[1, 7, 7] = 6  # 3x1 loses to the correct 2x2 rectangle.
    pred_canvas[2, 7, 7:9] = torch.tensor([6, 7])  # expands to 3x2.

    _, metrics = arc_verifier_reward(predictions, labels)

    # Undo the shared augmentation translation, then invoke the deployed crop.
    translated_predictions = torch.roll(pred_canvas, shifts=(-5, -7), dims=(1, 2))
    safe_labels = torch.where(labels == IGNORE_LABEL_ID, 0, labels)
    translated_labels = torch.roll(
        safe_labels.reshape(3, 30, 30), shifts=(-5, -7), dims=(1, 2)
    )
    expected = [
        np.array_equal(_crop(pred.numpy()), _crop(label.numpy()))
        for pred, label in zip(translated_predictions, translated_labels)
    ]

    assert metrics["decoded_exact"].bool().tolist() == expected
    assert expected == [True, True, False]


def test_arc_decoded_exact_matches_randomized_translated_evaluator_crops() -> None:
    generator = torch.Generator().manual_seed(820102)
    batch_size = 64
    labels = torch.full(
        (batch_size, 900), IGNORE_LABEL_ID, dtype=torch.long
    )
    predictions = torch.zeros(batch_size, 900, dtype=torch.long)
    label_canvas = labels.reshape(batch_size, 30, 30)
    pred_canvas = predictions.reshape(batch_size, 30, 30)
    origins: list[tuple[int, int]] = []
    for index in range(batch_size):
        height = int(torch.randint(1, 9, (), generator=generator))
        width = int(torch.randint(1, 9, (), generator=generator))
        row = int(torch.randint(0, 31 - height, (), generator=generator))
        column = int(torch.randint(0, 31 - width, (), generator=generator))
        origins.append((row, column))
        target = torch.randint(
            2, 12, (height, width), generator=generator, dtype=torch.long
        )
        label_canvas[index, row : row + height, column : column + width] = target
        pred_canvas[index, row : row + height, column : column + width] = target
        sparse_noise = torch.rand((30, 30), generator=generator) < 0.03
        random_colors = torch.randint(
            2, 12, (30, 30), generator=generator, dtype=torch.long
        )
        pred_canvas[index][sparse_noise] = random_colors[sparse_noise]
        if index % 4 == 0:
            pred_canvas[index, row, column] = 2 + int(target[0, 0] == 2)

    _, metrics = arc_verifier_reward(predictions, labels)
    safe_labels = torch.where(labels == IGNORE_LABEL_ID, 0, labels).reshape(
        batch_size, 30, 30
    )
    expected = []
    for prediction, label, (row, column) in zip(
        pred_canvas, safe_labels, origins, strict=True
    ):
        shifted_prediction = torch.roll(
            prediction, shifts=(-row, -column), dims=(0, 1)
        )
        shifted_label = torch.roll(label, shifts=(-row, -column), dims=(0, 1))
        expected.append(
            np.array_equal(
                _crop(shifted_prediction.numpy()), _crop(shifted_label.numpy())
            )
        )

    assert metrics["decoded_exact"].bool().tolist() == expected


def test_arc_exact_reward_implies_shape_and_zero_invalid_fraction() -> None:
    generator = torch.Generator().manual_seed(17)
    labels = torch.full((64, 900), IGNORE_LABEL_ID, dtype=torch.long)
    labels[:, :9] = torch.randint(2, 12, (64, 9), generator=generator)
    predictions = torch.randint(0, 13, (64, 900), generator=generator)
    predictions[:8].zero_()
    predictions[:8, :9] = labels[:8, :9]
    _, metrics = arc_verifier_reward(predictions, labels, exact_mode="strict")
    exact = metrics["exact"].bool()
    assert bool((metrics["dimensions"][exact] == 1).all())
    assert bool((metrics["invalid_fraction"][exact] == 0).all())


def test_arc_candidate_consensus_is_translation_invariant_and_shape_aware() -> None:
    predictions = torch.zeros(3, 16, dtype=torch.long)
    canvases = predictions.reshape(3, 4, 4)
    canvases[0, :2, :2] = torch.tensor([[2, 3], [4, 5]])
    canvases[1, 2:, 2:] = torch.tensor([[2, 3], [4, 5]])
    canvases[2, 1:3, 1:3] = torch.tensor([[2, 3], [4, 6]])

    utility, metrics = arc_candidate_consensus_utility(
        predictions,
        group_size=3,
        grid_size=4,
    )

    torch.testing.assert_close(utility, torch.tensor([0.9375, 0.9375, 0.875]))
    torch.testing.assert_close(metrics["consensus_utility"], utility)
    torch.testing.assert_close(
        metrics["consensus_candidate_exact_sibling"],
        torch.tensor([1.0, 1.0, 0.0]),
    )
    torch.testing.assert_close(
        metrics["consensus_candidate_exact_sibling_count"],
        torch.tensor([1.0, 1.0, 0.0]),
    )
    torch.testing.assert_close(
        metrics["consensus_pair_shape_match"], torch.ones(6)
    )
    torch.testing.assert_close(
        metrics["consensus_pair_cell_agreement"].mean(),
        torch.tensor(5.0 / 6.0),
    )
    torch.testing.assert_close(
        metrics["consensus_pair_exact"].mean(), torch.tensor(1.0 / 3.0)
    )


def test_arc_candidate_consensus_zeroes_blank_and_different_shape_pairs() -> None:
    predictions = torch.zeros(3, 16, dtype=torch.long)
    canvases = predictions.reshape(3, 4, 4)
    canvases[0, :2, :2] = torch.tensor([[2, 3], [4, 5]])
    canvases[2, 1, 1:3] = torch.tensor([2, 3])

    utility, metrics = arc_candidate_consensus_utility(
        predictions,
        group_size=3,
        grid_size=4,
    )

    assert torch.equal(utility, torch.zeros(3))
    assert torch.equal(metrics["consensus_pair_shape_match"], torch.zeros(6))
    assert torch.equal(metrics["consensus_pair_cell_agreement"], torch.zeros(6))
    assert torch.equal(metrics["consensus_pair_exact"], torch.zeros(6))
    assert torch.equal(
        metrics["consensus_candidate_exact_sibling_count"], torch.zeros(3)
    )


@pytest.mark.parametrize(
    ("predictions", "group_size", "grid_size", "message"),
    [
        (torch.zeros(3, 16, dtype=torch.long), 2, 4, "complete groups"),
        (torch.zeros(2, 15, dtype=torch.long), 2, 4, "shape"),
        (torch.zeros(2, 16, dtype=torch.long), 1, 4, "greater than one"),
        (torch.zeros(2, 16, dtype=torch.long), 2, 0, "positive integer"),
        (torch.full((2, 16), 12, dtype=torch.long), 2, 4, "outside"),
    ],
)
def test_arc_candidate_consensus_rejects_invalid_layouts(
    predictions: torch.Tensor,
    group_size: int,
    grid_size: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        arc_candidate_consensus_utility(
            predictions,
            group_size=group_size,
            grid_size=grid_size,
        )


def test_group_relative_advantages_zero_constant_groups() -> None:
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
    advantages, active = group_relative_advantages(rewards, group_size=3)
    assert active.tolist() == [True, False]
    assert torch.allclose(advantages[:3].mean(), torch.tensor(0.0), atol=1e-6)
    assert advantages[3:].tolist() == [0.0, 0.0, 0.0]


def test_self_conditioned_kl_weights_focus_changed_actions_and_stop_gradients() -> None:
    teacher = torch.tensor(
        [[[6.0, 0.0, -2.0], [0.0, 6.0, -2.0], [1.0, 1.0, 9.0]]],
        requires_grad=True,
    )
    student = torch.tensor(
        [[[0.0, 6.0, -2.0], [0.0, 5.8, -2.0], [9.0, 1.0, 1.0]]],
        requires_grad=True,
    )
    active = torch.tensor([[True, True, False]])
    weights, metrics = self_conditioned_kl_credit_weights(
        teacher,
        student,
        active,
        legal_tokens=torch.tensor([True, True, False]),
    )
    assert weights[0, 0] > weights[0, 1]
    assert weights[0, 2].item() == 0.0
    assert not weights.requires_grad
    assert metrics["sc_grpo_kl_threshold"] >= 1e-4
    assert 0 <= metrics["sc_grpo_weight_ess_fraction"] <= 1


def test_self_conditioned_kl_weights_are_zero_for_identical_policies() -> None:
    logits = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    weights, metrics = self_conditioned_kl_credit_weights(
        logits,
        logits,
        torch.ones((1, 2), dtype=torch.bool),
    )
    torch.testing.assert_close(weights, torch.zeros_like(weights))
    torch.testing.assert_close(
        metrics["sc_grpo_kl_threshold"], torch.tensor(1e-4)
    )


def test_self_conditioned_kl_weights_reject_empty_or_illegal_actions() -> None:
    logits = torch.zeros((1, 2, 3))
    with pytest.raises(ValueError, match="at least one active"):
        self_conditioned_kl_credit_weights(
            logits, logits, torch.zeros((1, 2), dtype=torch.bool)
        )
    with pytest.raises(ValueError, match="legal token"):
        self_conditioned_kl_credit_weights(
            logits,
            logits,
            torch.ones((1, 2), dtype=torch.bool),
            legal_tokens=torch.zeros(3, dtype=torch.bool),
        )


def test_token_exact_advantages_give_dense_cell_credit_and_ignore_padding() -> None:
    labels = torch.tensor([[2, 3, -100], [2, 3, -100]])
    predictions = torch.tensor([[2, 4, 9], [4, 3, 8]])

    advantages, active, metrics = token_exact_group_advantages(
        predictions,
        labels,
        group_size=2,
    )

    torch.testing.assert_close(
        advantages,
        torch.tensor([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]]),
    )
    assert active.tolist() == [[True, True, False]]
    torch.testing.assert_close(metrics["token_exact_correct_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["token_exact_active_cell_fraction"], torch.tensor(1.0))
    torch.testing.assert_close(
        metrics["token_exact_eligible_candidate_fraction"], torch.tensor(1.0)
    )


def test_token_exact_advantages_reject_different_valid_masks_within_group() -> None:
    predictions = torch.tensor([[2, 3], [2, 3]])
    labels = torch.tensor([[2, -100], [2, 3]])
    with pytest.raises(ValueError, match="valid target-cell masks differ"):
        token_exact_group_advantages(predictions, labels, group_size=2)


def test_token_exact_metrics_separate_color_and_eos_actions() -> None:
    labels = torch.tensor([[2, 1, -100], [2, 1, -100]])
    predictions = torch.tensor([[2, 9, 0], [9, 1, 0]])
    _, _, metrics = token_exact_group_advantages(predictions, labels, group_size=2)
    torch.testing.assert_close(metrics["token_exact_color_correct_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["token_exact_eos_correct_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["token_exact_active_color_fraction"], torch.tensor(1.0))
    torch.testing.assert_close(metrics["token_exact_active_eos_fraction"], torch.tensor(1.0))
    torch.testing.assert_close(metrics["token_exact_eos_action_fraction"], torch.tensor(0.5))


def test_token_exact_advantages_can_gate_low_accuracy_candidates() -> None:
    labels = torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5]])
    predictions = torch.tensor([[2, 3, 4, 9], [9, 9, 9, 5]])

    advantages, active, metrics = token_exact_group_advantages(
        predictions,
        labels,
        group_size=2,
        minimum_candidate_cell_accuracy=0.75,
    )

    assert advantages[0].abs().sum() > 0
    assert advantages[1].abs().sum() == 0
    assert active.tolist() == [[True, True, True, True]]
    torch.testing.assert_close(
        metrics["token_exact_eligible_candidate_fraction"], torch.tensor(0.5)
    )


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_token_exact_advantages_reject_invalid_candidate_gate(
    threshold: float,
) -> None:
    with pytest.raises(ValueError, match="minimum candidate cell accuracy"):
        token_exact_group_advantages(
            torch.tensor([[2], [3]]),
            torch.tensor([[2], [2]]),
            group_size=2,
            minimum_candidate_cell_accuracy=threshold,
        )


def test_discriminative_token_credit_weights_emphasize_side_specific_tokens() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[-1.0, 0.0], [0.0, 1.0]],
        ],
        requires_grad=True,
    )
    probabilities = torch.full((2, 2), 0.5, requires_grad=True)
    advantages = torch.tensor([1.0, -1.0])
    valid = torch.ones(2, 2, dtype=torch.bool)

    weights, metrics = discriminative_token_credit_weights(
        hidden,
        probabilities,
        advantages,
        valid,
    )

    torch.testing.assert_close(weights.mean(), torch.tensor(1.0))
    assert weights[0, 0] > weights[0, 1]
    assert weights[1, 0] > weights[1, 1]
    assert weights.requires_grad is False
    assert metrics["delta_degenerate_side"].item() == 0
    assert metrics["delta_positive_token_count"].item() == 2
    assert metrics["delta_negative_token_count"].item() == 2


def test_discriminative_token_credit_weights_use_uniform_degenerate_fallback() -> None:
    hidden = torch.randn(3, 4, 5)
    probability = torch.rand(3, 4)
    advantages = torch.tensor([1.0, 0.0, 2.0])
    valid = torch.tensor(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, False],
        ]
    )

    weights, metrics = discriminative_token_credit_weights(
        hidden,
        probability,
        advantages,
        valid,
    )

    assert torch.equal(weights[valid], torch.ones_like(weights[valid]))
    assert not bool(weights[~valid].any())
    assert metrics["delta_degenerate_side"].item() == 1


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("probability", torch.tensor([[1.1]])),
        ("advantage", torch.tensor([float("nan")])),
        ("hidden", torch.tensor([[[float("inf")]]])),
    ],
)
def test_discriminative_token_credit_weights_reject_invalid_inputs(
    field: str,
    replacement: torch.Tensor,
) -> None:
    values = {
        "hidden": torch.ones(1, 1, 1),
        "probability": torch.full((1, 1), 0.5),
        "advantage": torch.ones(1),
    }
    values[field] = replacement
    with pytest.raises(ValueError):
        discriminative_token_credit_weights(
            values["hidden"],
            values["probability"],
            values["advantage"],
            torch.ones(1, 1, dtype=torch.bool),
        )


def test_local_global_advantage_alignment_reports_credit_conflict() -> None:
    report = local_global_advantage_alignment(
        torch.tensor([[1.0, -1.0, 0.0], [-2.0, 2.0, 1.0]]),
        torch.tensor([1.0, -1.0]),
    )

    assert report["active_action_count"].item() == 5
    torch.testing.assert_close(
        report["sign_agreement_fraction"], torch.tensor(0.4)
    )
    torch.testing.assert_close(
        report["sign_conflict_fraction"], torch.tensor(0.6)
    )
    assert -1.0 <= report["advantage_cosine"].item() <= 1.0


def test_local_global_advantage_alignment_handles_inactive_credit() -> None:
    report = local_global_advantage_alignment(
        torch.zeros(2, 3), torch.tensor([1.0, -1.0])
    )

    assert all(value.item() == 0 for value in report.values())


def test_linear_auxiliary_anneal_has_clean_consolidation_tail() -> None:
    scales = [
        linear_auxiliary_anneal_scale(
            step, 100, start_fraction=0.5, end_fraction=0.8
        )
        for step in (50, 65, 80, 100)
    ]

    assert scales == pytest.approx([1.0, 0.5, 0.0, 0.0])


def test_linear_auxiliary_anneal_default_preserves_fixed_objective() -> None:
    assert [
        linear_auxiliary_anneal_scale(step, 3) for step in range(1, 4)
    ] == [1.0, 1.0, 1.0]


@pytest.mark.parametrize(
    ("step", "total", "start", "end"),
    [
        (0, 10, 0.5, 0.8),
        (11, 10, 0.5, 0.8),
        (1, 0, 0.5, 0.8),
        (1, 10, -0.1, 0.8),
        (1, 10, 0.9, 0.8),
        (1, 10, 0.5, float("nan")),
    ],
)
def test_linear_auxiliary_anneal_rejects_invalid_schedule(
    step: int, total: int, start: float, end: float
) -> None:
    with pytest.raises(ValueError):
        linear_auxiliary_anneal_scale(
            step, total, start_fraction=start, end_fraction=end
        )


def test_row_exact_view_groups_pool_all_views_and_candidates() -> None:
    labels = torch.tensor(
        [
            [2, 3, 4, 5],
            [2, 3, 4, 5],
            [2, 3, 4, 5],
            [2, 3, 4, 5],
        ]
    )
    predictions = torch.tensor(
        [
            [2, 3, 4, 5],  # both rows exact
            [2, 9, 4, 5],  # only row 1 exact
            [2, 3, 4, 9],  # only row 0 exact
            [2, 9, 4, 9],  # neither row exact
        ]
    )

    advantages, active, metrics = row_exact_view_group_advantages(
        predictions,
        labels,
        prompt_count=1,
        augmentation_views=2,
        group_size=2,
        grid_size=2,
    )

    torch.testing.assert_close(
        advantages,
        torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-1.0, -1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0, -1.0],
            ]
        ),
    )
    assert active.tolist() == [[True, True]]
    torch.testing.assert_close(metrics["row_exact_correct_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["row_exact_active_row_fraction"], torch.tensor(1.0))


def test_row_exact_view_groups_reject_nonaligned_valid_masks() -> None:
    labels = torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5], [2, 3, 4, 5], [2, 3, 4, -100]])
    with pytest.raises(ValueError, match="valid target masks differ"):
        row_exact_view_group_advantages(
            labels,
            labels,
            prompt_count=1,
            augmentation_views=2,
            group_size=2,
            grid_size=2,
        )


def test_row_exact_metrics_separate_content_rows_and_eos_boundary() -> None:
    labels = torch.tensor([[2, 1, 1, -100]] * 4)
    predictions = torch.tensor(
        [
            [2, 1, 1, 0],
            [9, 1, 1, 0],
            [2, 9, 1, 0],
            [9, 9, 9, 0],
        ]
    )
    _, _, metrics = row_exact_view_group_advantages(
        predictions,
        labels,
        prompt_count=1,
        augmentation_views=2,
        group_size=2,
        grid_size=2,
    )
    torch.testing.assert_close(metrics["row_exact_color_correct_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["row_exact_eos_correct_fraction"], torch.tensor(0.625))
    torch.testing.assert_close(metrics["row_exact_content_active_row_fraction"], torch.tensor(1.0))
    torch.testing.assert_close(metrics["row_exact_eos_only_row_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["row_exact_active_eos_only_row_fraction"], torch.tensor(1.0))


def test_partial_grid_potential_scores_only_committed_target_cells() -> None:
    labels = torch.tensor([[2, 3, -100], [2, 3, -100]])
    predictions = torch.tensor([[2, 9, 9], [4, 9, 7]])

    potential, metrics = partial_grid_potential(
        predictions,
        labels,
        mask_token_id=9,
        exact_bonus=1.0,
        incorrect_weight=1.0,
    )

    torch.testing.assert_close(potential, torch.tensor([0.5, -0.5]))
    torch.testing.assert_close(metrics["potential_committed_fraction"], torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(metrics["potential_exact"], torch.tensor([0.0, 0.0]))


def test_trajectory_potential_differences_telescope_to_final_potential() -> None:
    labels = torch.tensor([[2, 3, -100]])
    committed = torch.tensor(
        [
            [[2, 9, 9]],
            [[2, 4, 9]],
            [[2, 3, 9]],
        ]
    )

    differences, potentials, metrics = trajectory_potential_differences(
        committed,
        labels,
        mask_token_id=9,
        exact_bonus=1.0,
        incorrect_weight=1.0,
    )

    torch.testing.assert_close(differences.sum(dim=0), potentials[-1])
    torch.testing.assert_close(potentials[:, 0], torch.tensor([0.5, 0.0, 2.0]))
    assert metrics["trajectory_regression"][:, 0].tolist() == [0.0, 1.0, 0.0]


def test_continuous_time_reward_to_go_normalizes_group_and_time_jointly() -> None:
    running = torch.tensor(
        [
            [0.0, 2.0],
            [1.0, 3.0],
            [2.0, 4.0],
        ]
    )
    terminal = torch.tensor([0.0, 2.0])

    advantages, active, metrics = continuous_time_group_reward_to_go(
        running,
        terminal,
        prompt_count=1,
        augmentation_views=1,
        group_size=2,
    )

    joint_mean = running.mean()
    joint_std = running.std(correction=0)
    normalized_running = (running - joint_mean) / joint_std
    normalized_terminal = torch.tensor([-1.0, 1.0])
    expected = (
        torch.flip(
            torch.cumsum(torch.flip(normalized_running, dims=(0,)), dim=0),
            dims=(0,),
        )
        / 3.0
        + normalized_terminal
    )
    torch.testing.assert_close(advantages, expected)
    assert active.tolist() == [[True]]
    torch.testing.assert_close(
        metrics["continuous_time_normalized_running_reward"],
        normalized_running,
    )
    torch.testing.assert_close(metrics["continuous_time_terminal_advantage"], normalized_terminal)


def test_continuous_time_reward_to_go_zeroes_inactive_groups() -> None:
    advantages, active, metrics = continuous_time_group_reward_to_go(
        torch.full((4, 8), 0.5),
        torch.full((8,), 2.0),
        prompt_count=2,
        augmentation_views=2,
        group_size=2,
    )
    assert not active.any()
    assert torch.equal(advantages, torch.zeros_like(advantages))
    assert metrics["continuous_time_active_fraction"].item() == 0.0


def test_denoising_progress_weights_use_same_future_mask_and_extrapolate() -> None:
    final_predictions = torch.tensor([[0, 1, 2], [0, 1, 2]])
    state_tokens = torch.tensor(
        [
            [[3, 3, 3], [3, 3, 3]],
            [[0, 3, 3], [0, 3, 3]],
            [[0, 1, 3], [0, 1, 3]],
        ]
    )
    log_probs = torch.full((3, 2, 3, 4), -9.0)
    gathered_scores = torch.tensor(
        [
            [[-3.0, -3.0, -3.0], [-1.0, -1.0, -1.0]],
            [[-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0]],
            [[-1.0, -1.0, -1.0], [-3.0, -3.0, -3.0]],
        ]
    )
    log_probs.scatter_(
        -1,
        final_predictions.unsqueeze(0).unsqueeze(-1).expand(3, -1, -1, 1),
        gathered_scores.unsqueeze(-1),
    )

    weights, deltas, metrics = denoising_progress_weights(
        log_probs,
        state_tokens,
        final_predictions,
        mask_token_id=3,
        coefficient=0.5,
    )

    torch.testing.assert_close(
        deltas,
        torch.tensor([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]]),
    )
    torch.testing.assert_close(
        weights,
        torch.tensor([[1.5, 0.5], [1.5, 0.5], [1.5, 0.5]]),
    )
    torch.testing.assert_close(metrics["denoising_progress_zscore"], deltas)
    torch.testing.assert_close(metrics["denoising_progress_active_fraction"], torch.tensor(1.0))


def test_denoising_progress_coefficient_zero_is_exact_noop() -> None:
    weights, deltas, _ = denoising_progress_weights(
        torch.randn(2, 3, 4, 5),
        torch.full((2, 3, 4), 4),
        torch.zeros(3, 4, dtype=torch.long),
        mask_token_id=4,
        coefficient=0.0,
    )
    assert torch.equal(weights, torch.ones_like(weights))
    assert torch.equal(deltas, torch.zeros_like(deltas))


def test_denoising_progress_rejects_nonfinite_coefficient() -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        denoising_progress_weights(
            torch.randn(2, 3, 4, 5),
            torch.full((2, 3, 4), 4),
            torch.zeros(3, 4, dtype=torch.long),
            mask_token_id=4,
            coefficient=float("nan"),
        )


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
        generalized_view_advantages(torch.ones(3), prompt_count=1, augmentation_views=2, group_size=2)


def test_generalized_view_advantages_local_and_bundle_coefficients() -> None:
    rewards = torch.tensor([3.0, 0.0, 2.0, 0.0])

    # Local advantage only (generalization_coef = 0.0)
    adv_local, _, _ = generalized_view_advantages(
        rewards, prompt_count=1, augmentation_views=2, group_size=2, local_advantage_coef=1.0, generalization_coef=0.0
    )
    # Bundle advantage only (local_advantage_coef = 0.0)
    adv_bundle, _, _ = generalized_view_advantages(
        rewards, prompt_count=1, augmentation_views=2, group_size=2, local_advantage_coef=0.0, generalization_coef=1.0
    )
    # Combined advantage
    adv_combined, _, _ = generalized_view_advantages(
        rewards, prompt_count=1, augmentation_views=2, group_size=2, local_advantage_coef=1.0, generalization_coef=1.0
    )
    assert torch.allclose(adv_combined, adv_local + adv_bundle, atol=1e-5)


def test_dopsd_teacher_targets_use_actual_future_masked_states() -> None:
    probabilities = torch.full((1, 4, 3, 2), 0.5)
    probabilities[0, 1, 0] = torch.tensor([0.8, 0.2])
    probabilities[0, 1, 2] = torch.tensor([0.6, 0.4])
    probabilities[0, 2, 1] = torch.tensor([0.3, 0.7])
    probabilities[0, 2, 2] = torch.tensor([0.2, 0.8])
    trajectory_masked = torch.tensor(
        [
            [
                [True, True, True],
                [True, False, True],
                [False, True, True],
                [False, False, False],
            ]
        ]
    )

    targets, eligible, counts = dopsd_future_teacher_targets(
        probabilities,
        trajectory_masked,
        torch.tensor([0]),
        trajectory_masked[:, 0],
    )

    torch.testing.assert_close(
        targets[0],
        torch.tensor([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6]]),
    )
    assert eligible.all()
    assert counts.tolist() == [[1, 1, 2]]


def test_dopsd_jsd_stops_teacher_gradient_and_zeroes_unverified_rows() -> None:
    student_logits = torch.zeros(2, 2, 2, requires_grad=True)
    teacher_targets = torch.tensor(
        [
            [[0.9, 0.1], [0.2, 0.8]],
            [[0.1, 0.9], [0.8, 0.2]],
        ],
        requires_grad=True,
    )
    loss, metrics = dopsd_generalized_jsd_loss(
        student_logits,
        teacher_targets,
        torch.ones(2, 2, dtype=torch.bool),
        torch.tensor([True, False]),
    )
    loss.backward()

    assert loss > 0
    assert teacher_targets.grad is None
    assert student_logits.grad is not None
    assert student_logits.grad[0].abs().sum() > 0
    assert student_logits.grad[1].abs().sum() == 0
    assert metrics["dopsd_verified_row_fraction"] == pytest.approx(0.5)
    assert metrics["dopsd_active_row_fraction"] == pytest.approx(0.5)
    assert metrics["dopsd_eligible_cell_fraction"] == pytest.approx(0.5)


def test_dopsd_float_row_weights_scale_rows_without_renormalizing() -> None:
    student_logits = torch.zeros(2, 1, 2, requires_grad=True)
    teacher_targets = torch.tensor([[[0.9, 0.1]], [[0.9, 0.1]]])
    eligible = torch.ones(2, 1, dtype=torch.bool)
    weighted, metrics = dopsd_generalized_jsd_loss(
        student_logits, teacher_targets, eligible, torch.tensor([1.0, 0.25])
    )
    binary, _ = dopsd_generalized_jsd_loss(
        student_logits.detach(), teacher_targets, eligible, torch.ones(2)
    )
    torch.testing.assert_close(weighted, binary * 0.625)
    assert metrics["dopsd_row_weight_mean"] == pytest.approx(0.625)
    weighted.backward()
    assert student_logits.grad is not None
    first = student_logits.grad[0].norm()
    second = student_logits.grad[1].norm()
    torch.testing.assert_close(second, first * 0.25)


@pytest.mark.parametrize("weights", [torch.tensor([-0.1]), torch.tensor([1.1]), torch.tensor([float("nan")])])
def test_dopsd_rejects_invalid_row_weights(weights: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"finite in \[0, 1\]"):
        dopsd_generalized_jsd_loss(
            torch.zeros(1, 1, 2),
            torch.full((1, 1, 2), 0.5),
            torch.ones(1, 1, dtype=torch.bool),
            weights,
        )


def test_dopsd_endpoint_divergences_match_forward_and_reverse_kl() -> None:
    student_logits = torch.tensor([[[0.4, -0.2, 0.1]]], requires_grad=True)
    teacher = torch.tensor([[[0.7, 0.2, 0.1]]])
    eligible = torch.ones(1, 1, dtype=torch.bool)
    verified = torch.ones(1, dtype=torch.bool)
    student_log = student_logits.log_softmax(dim=-1)
    student = student_log.exp()
    teacher_log = teacher.log()

    forward, forward_metrics = dopsd_generalized_jsd_loss(
        student_logits, teacher, eligible, verified, beta=0.0
    )
    reverse, reverse_metrics = dopsd_generalized_jsd_loss(
        student_logits, teacher, eligible, verified, beta=1.0
    )

    torch.testing.assert_close(
        forward,
        (teacher * (teacher_log - student_log)).sum(),
    )
    torch.testing.assert_close(
        reverse,
        (student * (student_log - teacher_log)).sum(),
    )
    assert forward_metrics["dopsd_divergence_beta"] == pytest.approx(0.0)
    assert reverse_metrics["dopsd_divergence_beta"] == pytest.approx(1.0)


def test_dopsd_rejects_beta_outside_closed_unit_interval() -> None:
    tensors = (
        torch.zeros(1, 1, 2),
        torch.full((1, 1, 2), 0.5),
        torch.ones(1, 1, dtype=torch.bool),
        torch.ones(1, dtype=torch.bool),
    )
    for beta in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match=r"in \[0, 1\]"):
            dopsd_generalized_jsd_loss(*tensors, beta=beta)


def test_dopsd_teacher_targets_reject_off_trajectory_student_mask() -> None:
    probabilities = torch.full((1, 3, 2, 2), 0.5)
    trajectory_masked = torch.tensor([[[True, True], [True, False], [False, False]]])
    with pytest.raises(ValueError, match="not the recorded mask"):
        dopsd_future_teacher_targets(
            probabilities,
            trajectory_masked,
            torch.tensor([0]),
            torch.tensor([[True, False]]),
        )


def test_topd_trace_filter_and_stopped_sampled_reverse_kl_gradient() -> None:
    student_logits = torch.tensor(
        [[[0.0, 1.0, -torch.inf], [1.0, 0.0, -torch.inf]]],
        requires_grad=True,
    )
    teacher_logits = torch.tensor(
        [[[2.0, 0.0, -torch.inf], [0.0, 2.0, -torch.inf]]],
        requires_grad=True,
    )
    student_log_probabilities = student_logits.log_softmax(dim=-1)
    teacher_log_probabilities = teacher_logits.log_softmax(dim=-1)
    sampled_tokens = torch.tensor([[0, 0]])
    accepted = torch.tensor([[True, True]])
    # The second sampled proposal is overwritten in the final response and
    # must not contribute to the trace-aligned update.
    final_predictions = torch.tensor([[0, 1]])
    valid = torch.tensor([[True, True]])

    loss, metrics = topd_trace_aligned_score_function_loss(
        student_log_probabilities,
        teacher_log_probabilities,
        sampled_tokens,
        accepted,
        final_predictions,
        valid,
    )
    loss.backward()

    assert metrics["topd_trace_retained_fraction"] == pytest.approx(0.5)
    assert metrics["topd_trace_active_cell_fraction"] == pytest.approx(0.5)
    assert metrics["topd_trace_active_row_fraction"] == pytest.approx(1.0)
    assert metrics["topd_retained_actions"] == pytest.approx(1.0)
    assert metrics["topd_log_probability_gap"] > 0
    assert metrics["topd_teacher_preferred_fraction"] == pytest.approx(1.0)
    assert student_logits.grad is not None
    assert student_logits.grad[0, 0, 0] < 0
    assert student_logits.grad[0, 1].abs().sum() == 0
    assert teacher_logits.grad is None


def test_topd_exact_reverse_kl_uses_full_vocab_only_at_retained_positions() -> None:
    student_logits = torch.tensor(
        [[[0.0, 1.0, -torch.inf], [1.0, 0.0, -torch.inf]]],
        requires_grad=True,
    )
    teacher_logits = torch.tensor(
        [[[2.0, 0.0, -torch.inf], [0.0, 2.0, -torch.inf]]],
        requires_grad=True,
    )
    student_log = student_logits.log_softmax(dim=-1)
    teacher_log = teacher_logits.log_softmax(dim=-1)
    sampled_tokens = torch.tensor([[0, 0]])
    accepted = torch.tensor([[True, True]])
    final_predictions = torch.tensor([[0, 1]])
    valid = torch.tensor([[True, True]])

    loss, metrics = topd_trace_aligned_reverse_kl_loss(
        student_log,
        teacher_log,
        sampled_tokens,
        accepted,
        final_predictions,
        valid,
    )
    finite = torch.isfinite(student_log[0, 0])
    expected = (
        student_log[0, 0, finite].exp()
        * (
            student_log[0, 0, finite]
            - teacher_log[0, 0, finite].detach()
        )
    ).sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()

    assert metrics["topd_trace_retained_fraction"] == pytest.approx(0.5)
    assert metrics["topd_retained_actions"] == pytest.approx(1.0)
    torch.testing.assert_close(metrics["topd_reverse_kl_exact"], expected.detach())
    assert student_logits.grad is not None
    assert student_logits.grad[0, 0].abs().sum() > 0
    assert student_logits.grad[0, 1].abs().sum() == 0
    assert teacher_logits.grad is None


def test_denoising_order_diagnostics_exclude_forced_final_reveal_and_padding() -> None:
    probabilities = torch.tensor(
        [
            [
                [
                    [0.8, 0.1, 0.1],
                    [0.2, 0.5, 0.3],
                    [0.1, 0.2, 0.7],
                    [0.3, 0.3, 0.4],
                ],
                [[0.4, 0.3, 0.3]] * 4,
                [[0.3, 0.3, 0.4]] * 4,
            ]
        ]
    )
    trajectory_masked = torch.tensor(
        [
            [
                [True, True, True, True],
                [False, True, True, True],
                [False, False, False, False],
            ]
        ]
    )
    labels = torch.tensor([[0, 1, -100, 2]])

    metrics = denoising_order_confidence_diagnostics(
        probabilities,
        trajectory_masked,
        labels,
        ignore_label_id=-100,
    )

    assert metrics["ordering_comparable_transition_fraction"] == pytest.approx(0.5)
    assert metrics["ordering_revealed_cell_fraction"] == pytest.approx(1 / 3)
    assert metrics["ordering_revealed_confidence"] == pytest.approx(0.8)
    assert metrics["ordering_retained_confidence"] == pytest.approx(0.45)
    assert metrics["ordering_confidence_gap"] == pytest.approx(0.35)
    assert metrics["ordering_revealed_gold_probability"] == pytest.approx(0.8)
    assert metrics["ordering_retained_gold_probability"] == pytest.approx(0.45)
    assert metrics["ordering_gold_probability_gap"] == pytest.approx(0.35)

    # Rollout labels are often int32; gather() requires int64 indices.
    metrics_i32 = denoising_order_confidence_diagnostics(
        probabilities,
        trajectory_masked,
        labels.to(torch.int32),
        ignore_label_id=-100,
    )
    assert metrics_i32["ordering_confidence_gap"] == pytest.approx(0.35)
    assert metrics_i32["ordering_gold_probability_gap"] == pytest.approx(0.35)


def test_monotonic_commit_rule_separates_confidence_from_margin() -> None:
    probabilities = torch.tensor(
        [[[0.70, 0.29, 0.005, 0.005, 1e-9],
          [0.65, 0.12, 0.11, 0.12, 1e-9],
          [0.25, 0.25, 0.25, 0.25, 1e-9]]],
        dtype=torch.float32,
    )
    logits = probabilities.log()
    still_masked = torch.tensor([[True, True, False]])

    confidence, confidence_scores = monotonic_fixed_cardinality_commit_mask(
        logits, still_masked, 1, mask_token_id=4, score_rule="confidence"
    )
    margin, margin_scores = monotonic_fixed_cardinality_commit_mask(
        logits, still_masked, 1, mask_token_id=4, score_rule="margin"
    )

    assert confidence.tolist() == [[True, False, False]]
    assert margin.tolist() == [[False, True, False]]
    assert confidence_scores[0, 0] > confidence_scores[0, 1]
    assert margin_scores[0, 1] > margin_scores[0, 0]
    assert torch.isneginf(confidence_scores[0, 2])


def test_monotonic_commit_rule_uses_stable_raster_ties_and_validates_counts() -> None:
    logits = torch.zeros(1, 4, 5)
    still_masked = torch.tensor([[False, True, True, True]])
    commit, _ = monotonic_fixed_cardinality_commit_mask(
        logits, still_masked, 2, mask_token_id=4, score_rule="confidence"
    )
    assert commit.tolist() == [[False, True, True, False]]

    with pytest.raises(ValueError, match="exceeds eligible"):
        monotonic_fixed_cardinality_commit_mask(
            logits, still_masked, 4, mask_token_id=4, score_rule="confidence"
        )
