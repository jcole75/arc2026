from __future__ import annotations

import torch
import pytest
from torch import nn

from models.drm_rl import PrismQualityHead
from models.losses import ACTLossHeadV2, diffusion_corruption_diagnostics
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningModel,
)
from models.route_loop import RouteLoopContext, SparseRoutedSwiGLU
from pretrain import (
    TrainState,
    _attach_self_generated_error_controls,
    _replace_drm_discrete_readout_metrics,
    _upgrade_dense_checkpoint_to_route_loop,
)
from types import SimpleNamespace


def _config(*, route_loop: bool) -> RecursiveReasoningConfig:
    return RecursiveReasoningConfig(
        batch_size=2,
        seq_len=16,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=2,
        hidden_size=32,
        expansion=2,
        num_heads=4,
        pos_encodings="rope",
        halt_max_steps=2,
        halt_exploration_prob=0.0,
        forward_dtype="float32",
        puzzle_emb_len=1,
        support_context=True,
        support_encoder_channels=8,
        discrete_diffusion_init=True,
        route_loop_num_experts=4 if route_loop else 0,
        route_loop_top_k=2,
        route_loop_expert_rank=8,
        route_loop_task_shortlist=3,
    )


def _batch() -> dict[str, torch.Tensor]:
    return {
        "inputs": torch.randint(0, 12, (2, 16)),
        "labels": torch.randint(0, 12, (2, 16)),
        "puzzle_identifiers": torch.zeros(2, dtype=torch.long),
        "support_inputs": torch.randint(0, 12, (2, 2, 16)),
        "support_labels": torch.randint(0, 12, (2, 2, 16)),
        "support_mask": torch.ones(2, 2, dtype=torch.bool),
    }


def _context() -> RouteLoopContext:
    return RouteLoopContext(
        task_vector=torch.randn(2, 32),
        outer_timestep=torch.tensor([0.25, 0.75]),
        mask_fraction=torch.tensor([0.2, 0.8]),
        inner_step=0,
        inner_steps=1,
        mode=0,
        route_call=0,
    )


def test_prism_quality_head_reads_frozen_final_cell_states() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    head = PrismQualityHead(hidden_size=32)
    model.set_prism_quality_head(head)
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)

    _carry, outputs = model(carry=carry, batch=batch)

    assert outputs["prism_quality_logits"].shape == (2, 16)
    assert not any(parameter.requires_grad for parameter in head.parameters())


def test_route_loop_starts_as_exact_shared_ffn() -> None:
    routed = SparseRoutedSwiGLU(
        hidden_size=32,
        expansion=2,
        grid_tokens=16,
        prefix_tokens=1,
        num_experts=4,
        top_k=2,
        expert_rank=8,
        task_shortlist=3,
        layer_index=0,
        routing_mode="learned",
        iter_norm=True,
        norm_eps=1e-5,
    )
    hidden = torch.randn(2, 17, 32)

    expected = routed.shared(hidden)
    actual = routed(hidden, route_loop_context=_context())

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_route_loop_fixed_route_only_updates_selected_experts() -> None:
    routed = SparseRoutedSwiGLU(
        hidden_size=32,
        expansion=2,
        grid_tokens=16,
        prefix_tokens=1,
        num_experts=4,
        top_k=2,
        expert_rank=8,
        task_shortlist=3,
        layer_index=0,
        routing_mode="fixed",
        iter_norm=False,
        norm_eps=1e-5,
        forced_experts=(0, 2),
    )
    output = routed(
        torch.randn(2, 17, 32),
        route_loop_context=_context(),
    )
    output.sum().backward()

    assert routed.experts[0].up.weight.grad is not None
    assert routed.experts[2].up.weight.grad is not None
    assert routed.experts[1].up.weight.grad is None
    assert routed.experts[3].up.weight.grad is None


def test_dense_checkpoint_converts_to_bit_exact_route_loop() -> None:
    dense_config = _config(route_loop=False)
    route_config = _config(route_loop=True)
    dense = ACTLossHeadV2(
        RecursiveReasoningModel(dense_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    routed = ACTLossHeadV2(
        RecursiveReasoningModel(route_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    upgraded = _upgrade_dense_checkpoint_to_route_loop(
        dense.state_dict(), routed
    )
    routed.load_state_dict(upgraded)
    dense.eval()
    routed.eval()
    batch = _batch()

    dense_carry = dense.initial_carry(batch)
    routed_carry = routed.initial_carry(batch)
    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense_carry,
            batch=batch,
            return_keys=("logits",),
        )
        _, _, route_metrics, routed_outputs, _ = routed(
            carry=routed_carry,
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and routed_outputs is not None
    torch.testing.assert_close(
        routed_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )
    assert "route_loop_expert_0_load" in route_metrics


def test_drm_eval_carry_tracks_outer_clock_and_mask_fraction() -> None:
    model = RecursiveReasoningModel(_config(route_loop=True).model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    predictions[:, :4] = model.config.mask_token_id
    logits = torch.zeros(
        *predictions.shape,
        model.config.vocab_size,
    )

    updated = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
    )

    assert updated.recurrent_state.outer_timestep is not None
    assert updated.recurrent_state.mask_fraction is not None
    torch.testing.assert_close(
        updated.recurrent_state.outer_timestep,
        torch.full((2,), 500 / 999),
    )
    # Uniform remasking may add masks, but the four explicit masks remain.
    assert torch.all(updated.recurrent_state.mask_fraction >= 0.25)


def test_taps_eval_forward_perturbs_prefix_with_exact_scale_zero_control() -> None:
    torch.manual_seed(123)
    batch = _batch()
    base_config = _config(route_loop=False)
    taps_config = base_config.model_copy(
        update={
            "diffusion_inference_time_annealed_perturbation": True,
            "diffusion_inference_taps_maximum_scale": 0.2,
            "diffusion_inference_taps_mixing_coefficient": 0.9,
        }
    )
    zero_config = taps_config.model_copy(
        update={"diffusion_inference_taps_maximum_scale": 0.0}
    )
    base = RecursiveReasoningModel(base_config.model_dump()).eval()
    taps = RecursiveReasoningModel(taps_config.model_dump()).eval()
    zero = RecursiveReasoningModel(zero_config.model_dump()).eval()
    taps.load_state_dict(base.state_dict())
    zero.load_state_dict(base.state_dict())

    carries = [model.initial_carry(batch) for model in (base, taps, zero)]
    for carry in carries:
        carry.recurrent_state.outer_timestep = torch.full((2,), 0.6)

    torch.manual_seed(77)
    _, base_outputs = base(carries[0], batch)
    base_rng_state = torch.random.get_rng_state()
    torch.manual_seed(77)
    _, taps_outputs = taps(carries[1], batch)
    taps_rng_state = torch.random.get_rng_state()
    torch.manual_seed(77)
    _, zero_outputs = zero(carries[2], batch)
    zero_rng_state = torch.random.get_rng_state()

    torch.testing.assert_close(
        taps_outputs["taps_conditioning_amplitude"],
        torch.full((2,), 0.1),
    )
    assert not torch.equal(taps_outputs["logits"], base_outputs["logits"])
    assert not torch.equal(taps_rng_state, base_rng_state)
    assert torch.equal(
        zero_outputs["taps_conditioning_amplitude"], torch.zeros(2)
    )
    assert torch.equal(zero_outputs["logits"], base_outputs["logits"])
    assert torch.equal(zero_rng_state, base_rng_state)


def test_taps_accepts_legacy_scheduler_first_boundary_above_one() -> None:
    config = _config(route_loop=False).model_copy(
        update={
            "diffusion_inference_time_annealed_perturbation": True,
            "diffusion_inference_taps_maximum_scale": 0.2,
        }
    )
    model = RecursiveReasoningModel(config.model_dump()).eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    carry.recurrent_state.outer_timestep = torch.full((2,), 1000 / 999)

    _, outputs = model(carry, batch)

    assert torch.equal(
        outputs["taps_conditioning_amplitude"], torch.zeros(2)
    )


def test_drm_refinement_carry_starts_from_partial_draft_and_resets_state() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    carry.step_count.fill_(7)
    carry.is_halted.fill_(True)
    draft = torch.ones_like(batch["labels"])
    draft[:, :4] = model.config.mask_token_id

    refined = model.initialize_drm_refinement_carry(
        carry,
        draft,
        initial_timestep=250,
        mask_token_id=model.config.mask_token_id,
    )

    expected = model.core._embed_labels(draft, carry.task_prefix)
    torch.testing.assert_close(refined.recurrent_state.decode_latent, expected)
    torch.testing.assert_close(
        refined.recurrent_state.mask_fraction,
        torch.full((2,), 0.25),
    )
    torch.testing.assert_close(
        refined.recurrent_state.outer_timestep,
        torch.full((2,), 250 / 999),
    )
    assert refined.step_count.eq(0).all()
    assert not refined.is_halted.any()
    assert refined.task_prefix is carry.task_prefix


def test_drm_training_state_accepts_self_generated_token_override() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.train()
    batch = _batch()
    initial = batch["labels"].clone()
    mask = torch.zeros_like(initial, dtype=torch.bool)
    mask[:, :4] = True
    initial[mask] = 2
    batch["drm_training_initial_tokens"] = initial
    batch["drm_training_initial_timesteps"] = torch.tensor([250, 500])
    batch["drm_training_initial_mask"] = mask

    carry = model.initial_carry(batch)

    expected = model.core._embed_labels(initial, carry.task_prefix)
    torch.testing.assert_close(carry.recurrent_state.decode_latent, expected)
    torch.testing.assert_close(
        carry.recurrent_state.mask_fraction,
        torch.full((2,), 0.25),
    )
    torch.testing.assert_close(
        carry.recurrent_state.outer_timestep,
        torch.tensor([250 / 999, 500 / 999]),
    )


def test_self_generated_error_second_pass_backpropagates_through_real_drm() -> None:
    base = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    wrapped = ACTLossHeadV2(base, "stablemax_cross_entropy")
    wrapped.train()
    batch = _batch()
    state = TrainState(
        model=wrapped,
        optimizers=[],
        optimizer_lrs=[],
        carry=None,
        step=4,
        total_steps=10,
    )
    config = SimpleNamespace(
        seed=23,
        arch=SimpleNamespace(
            self_generated_error_training=True,
            self_generated_error_probability=1.0,
            self_generated_error_min_mask_ratio=0.4,
            self_generated_error_max_mask_ratio=0.6,
            discrete_diffusion_init=True,
        ),
    )

    metrics, auxiliary_loss = _attach_self_generated_error_controls(
        config,
        state,
        batch,
        rank=0,
    )
    carry = wrapped.initial_carry(batch)
    _carry, loss, _metrics, _outputs, _done = wrapped(
        carry=carry,
        batch=batch,
        return_keys=[],
    )
    loss.backward()

    assert metrics["self_generated_error_active"].item() == 2
    assert auxiliary_loss is None
    assert batch["drm_training_initial_mask"].any()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in wrapped.parameters()
    )


def test_proseco_full_draft_keeps_both_real_drm_losses_differentiable() -> None:
    base = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    wrapped = ACTLossHeadV2(base, "stablemax_cross_entropy")
    wrapped.train()
    batch = _batch()
    state = TrainState(
        model=wrapped,
        optimizers=[],
        optimizer_lrs=[],
        carry=None,
        step=4,
        total_steps=10,
    )
    config = SimpleNamespace(
        seed=23,
        arch=SimpleNamespace(
            self_generated_error_training=True,
            self_generated_error_probability=1.0,
            self_generated_error_min_mask_ratio=0.4,
            self_generated_error_max_mask_ratio=0.6,
            self_generated_error_mode="proseco",
            discrete_diffusion_init=True,
        ),
    )

    metrics, denoising_loss = _attach_self_generated_error_controls(
        config,
        state,
        batch,
        rank=0,
    )
    assert denoising_loss is not None and denoising_loss.requires_grad
    assert not batch["drm_training_initial_mask"].any()
    assert batch["self_generated_error_mask"].any()

    carry = wrapped.initial_carry(batch)
    _carry, correction_loss, _metrics, _outputs, _done = wrapped(
        carry=carry,
        batch=batch,
        return_keys=[],
    )
    (denoising_loss + correction_loss).backward()

    assert metrics["self_generated_error_full_draft_fraction"].item() == 2
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in wrapped.parameters()
    )


def test_scdd_inspired_uniform_transition_adds_visible_training_noise() -> None:
    config = _config(route_loop=False)
    config.diffusion_uniform_transition_peak = 0.2
    model = RecursiveReasoningModel(config.model_dump())
    model.train()
    batch = _batch()

    torch.manual_seed(3)
    state = model.core.diffusion_state(batch, task_prefix=None)

    uniform = batch["diffusion_uniform_transition_fraction"]
    changed = batch["diffusion_uniform_transition_changed_fraction"]
    assert uniform.shape == changed.shape == (2,)
    assert uniform.sum() > 0
    assert torch.all(changed <= uniform)
    assert state.mask_fraction is not None
    assert torch.all(state.mask_fraction + uniform <= 1.0 + 1e-6)


def test_scdd_inspired_uniform_transition_peak_is_bounded() -> None:
    config = _config(route_loop=False)
    config.diffusion_uniform_transition_peak = 0.21
    with pytest.raises(ValueError, match="uniform_transition_peak"):
        RecursiveReasoningModel(config.model_dump())


def test_training_timestep_window_restricts_sampled_mask_times() -> None:
    config = _config(route_loop=False)
    config.diffusion_training_timestep_min_fraction = 0.45
    config.diffusion_training_timestep_max_fraction = 0.55
    model = RecursiveReasoningModel(config.model_dump())
    model.train()
    batch = _batch()

    torch.manual_seed(11)
    state = model.core.diffusion_state(batch, task_prefix=None)

    sampled = batch["diffusion_training_timestep_fraction"]
    assert torch.all(sampled >= 0.45)
    assert torch.all(sampled < 0.55)
    torch.testing.assert_close(
        sampled,
        batch["diffusion_training_mask_ratio"],
        rtol=0,
        atol=0,
    )
    diagnostics = diffusion_corruption_diagnostics(batch)
    assert set(diagnostics) >= {
        "diffusion_training_timestep_fraction",
        "diffusion_training_mask_ratio",
    }
    assert state.outer_timestep is not None


def test_default_training_timestep_window_preserves_historical_draw() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.train()
    batch = _batch()
    timestep_count = model.core.masking_scheduler.num_train_timesteps

    torch.manual_seed(17)
    torch.rand(batch["labels"].shape)
    expected = torch.randint(0, timestep_count, (batch["labels"].shape[0],))
    torch.manual_seed(17)
    model.core.diffusion_state(batch, task_prefix=None)

    torch.testing.assert_close(
        batch["diffusion_training_timestep_fraction"],
        expected.to(torch.float32) / timestep_count,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [(-0.1, 0.5), (0.5, 0.5), (0.7, 0.6), (0.0, 1.1)],
)
def test_training_timestep_window_validation(
    minimum: float,
    maximum: float,
) -> None:
    config = _config(route_loop=False)
    config.diffusion_training_timestep_min_fraction = minimum
    config.diffusion_training_timestep_max_fraction = maximum

    with pytest.raises(ValueError, match="timestep fractions"):
        RecursiveReasoningModel(config.model_dump())


def test_loss_head_exposes_internal_training_logits_with_gradient() -> None:
    wrapped = ACTLossHeadV2(
        RecursiveReasoningModel(_config(route_loop=False).model_dump()),
        "stablemax_cross_entropy",
    )
    wrapped.train()
    batch = _batch()
    carry = wrapped.initial_carry(batch)

    _, _loss, _metrics, outputs, _done = wrapped(
        carry=carry,
        batch=batch,
        return_keys=["_training_logits"],
    )

    assert outputs["_training_logits"].requires_grad
    outputs["_training_logits"].square().mean().backward()
    assert any(parameter.grad is not None for parameter in wrapped.parameters())


def test_drm_eval_self_conditioning_zero_is_exact_historical_path() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.randn(
        *predictions.shape,
        model.config.vocab_size,
    )

    torch.manual_seed(19)
    historical = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
    )
    torch.manual_seed(19)
    explicit_zero = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        self_conditioning_weight=0.0,
        self_conditioning_temperature=0.7,
    )

    torch.testing.assert_close(
        explicit_zero.recurrent_state.decode_latent,
        historical.recurrent_state.decode_latent,
        rtol=0,
        atol=0,
    )


def test_drm_eval_self_conditioning_preserves_expected_embedding() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.randn(
        *predictions.shape,
        model.config.vocab_size,
    )

    updated = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        # A ratio of one remasks every cell on the uniform-noise path.
        timestep=model.core.masking_scheduler.num_train_timesteps,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        self_conditioning_weight=1.0,
        self_conditioning_temperature=1.0,
    )

    embedding_weight = model.core.embed_tokens_labels.embedding_weight
    expected_raw = torch.softmax(logits.float(), dim=-1).to(
        embedding_weight.dtype
    ).matmul(embedding_weight)
    historical_masked = model.core._embed_labels(
        torch.full_like(predictions, model.config.mask_token_id),
        carry.task_prefix,
    )[:, model.core.puzzle_emb_len :]
    expected = historical_masked + (
        model.core.embed_scale
        * (
            expected_raw
            - embedding_weight[model.config.mask_token_id].view(1, 1, -1)
        )
    ).to(historical_masked.dtype)
    torch.testing.assert_close(
        updated.recurrent_state.decode_latent[:, model.core.puzzle_emb_len :],
        expected,
    )


def test_drm_eval_xflow_persists_soft_progress_and_finishes_clean() -> None:
    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.full(
        (*predictions.shape, model.config.vocab_size),
        -4.0,
    )
    logits[..., 1] = 4.0
    decoder_state: dict[str, torch.Tensor] = {}
    current_grid = torch.full_like(predictions, model.config.mask_token_id)

    updated, current_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        xflow_enabled=True,
        current_grid_tokens=current_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )

    assert decoder_state["xflow_progress"].shape == predictions.shape
    assert (decoder_state["xflow_progress"] > 0).all()
    assert decoder_state["xflow_last_hard_committed"].sum().item() == predictions.shape[0]
    torch.testing.assert_close(
        updated.recurrent_state.decode_latent[:, model.core.puzzle_emb_len :],
        decoder_state["xflow_state"],
    )

    terminal, current_grid = model.update_drm_eval_carry(
        updated,
        {"preds": predictions, "logits": logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        xflow_enabled=True,
        current_grid_tokens=current_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert torch.equal(current_grid, predictions)
    assert torch.equal(
        decoder_state["xflow_progress"],
        torch.ones_like(decoder_state["xflow_progress"]),
    )
    expected = model.core._embed_labels(predictions, carry.task_prefix)
    torch.testing.assert_close(
        terminal.recurrent_state.decode_latent[:, model.core.puzzle_emb_len :],
        expected[:, model.core.puzzle_emb_len :],
    )


def test_drm_eval_revocable_scheduler_controls_production_remasking() -> None:
    class IncreasingPositionScheduler(nn.Module):
        def forward(
            self,
            features: torch.Tensor,
            eligible_mask: torch.Tensor,
        ) -> torch.Tensor:
            scores = torch.arange(
                features.shape[1],
                device=features.device,
                dtype=torch.float32,
            ).expand(features.shape[0], -1)
            return scores.masked_fill(~eligible_mask, -torch.inf)

    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    model.set_revocable_scheduler(IncreasingPositionScheduler())
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.randn(*predictions.shape, model.config.vocab_size)
    current_grid = torch.full_like(predictions, model.config.mask_token_id)

    updated, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    assert next_grid[:, :8].eq(model.config.mask_token_id).all()
    assert next_grid[:, 8:].eq(1).all()
    torch.testing.assert_close(
        updated.recurrent_state.mask_fraction,
        torch.full((2,), 0.5),
    )


def test_drm_eval_remedi_prior_scheduler_uses_dense_quality_logits() -> None:
    from models.drm_rl import RevocableSchedulerHead

    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    model.set_revocable_scheduler(
        RevocableSchedulerHead(
            input_dim=7,
            hidden_dim=8,
            num_heads=2,
            feedforward_dim=16,
            prior_feature_index=6,
        )
    )
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.randn(*predictions.shape, model.config.vocab_size)
    quality_logits = torch.linspace(-4, 4, predictions.shape[1]).expand_as(
        predictions
    )
    current_grid = torch.full_like(predictions, model.config.mask_token_id)

    _updated, next_grid = model.update_drm_eval_carry(
        carry,
        {
            "preds": predictions,
            "logits": logits,
            "prism_quality_logits": quality_logits,
        },
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    assert next_grid[:, :8].eq(model.config.mask_token_id).all()
    assert next_grid[:, 8:].eq(1).all()

    with pytest.raises(RuntimeError, match="confidence head"):
        model.update_drm_eval_carry(
            carry,
            {"preds": predictions, "logits": logits},
            timestep=500,
            mask_token_id=model.config.mask_token_id,
            puzzle_prefix=prefix,
            current_grid_tokens=current_grid,
            return_grid_tokens=True,
        )


def test_drm_eval_latent_upm_scheduler_uses_frozen_final_cell_states() -> None:
    class LatentCoordinateScheduler(nn.Module):
        input_dim = 36
        feature_mode = "latent_upm"

        def forward(
            self,
            features: torch.Tensor,
            eligible_mask: torch.Tensor,
        ) -> torch.Tensor:
            # The first frozen hidden coordinate is the controlled test score.
            return features[..., 0].masked_fill(~eligible_mask, -torch.inf)

    model = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    model.eval()
    model.set_revocable_scheduler(LatentCoordinateScheduler())
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.randn(*predictions.shape, model.config.vocab_size)
    hidden = torch.zeros(2, 16, 32)
    hidden[..., 0] = torch.arange(16, dtype=torch.float32)
    current_grid = torch.full_like(predictions, model.config.mask_token_id)

    _updated, next_grid = model.update_drm_eval_carry(
        carry,
        {
            "preds": predictions,
            "logits": logits,
            "revocable_scheduler_hidden_states": hidden,
        },
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    assert next_grid[:, :8].eq(model.config.mask_token_id).all()
    assert next_grid[:, 8:].eq(1).all()

    with pytest.raises(RuntimeError, match="final cell states"):
        model.update_drm_eval_carry(
            carry,
            {"preds": predictions, "logits": logits},
            timestep=500,
            mask_token_id=model.config.mask_token_id,
            puzzle_prefix=prefix,
            current_grid_tokens=current_grid,
            return_grid_tokens=True,
        )


def test_drm_eval_monotonic_confidence_preserves_cells_and_fixed_progress() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_monotonic_rule = "confidence"
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current = torch.full_like(
        batch["labels"], model.config.mask_token_id, dtype=torch.int32
    )
    current[:, 0] = 7
    logits = torch.zeros(*current.shape, model.config.vocab_size)
    logits[..., 1] = torch.arange(16, dtype=torch.float32)
    decoder_state: dict[str, torch.Tensor] = {}

    _, halfway = model.update_drm_eval_carry(
        carry,
        {"preds": logits.argmax(dim=-1), "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert halfway[:, 0].eq(7).all()
    assert (~halfway.eq(model.config.mask_token_id)).sum(dim=1).tolist() == [8, 8]
    assert decoder_state["monotonic_last_commit_count"].tolist() == [7, 7]

    later_logits = torch.zeros_like(logits)
    later_logits[..., 2] = torch.flip(torch.arange(16, dtype=torch.float32), (0,))
    _, later = model.update_drm_eval_carry(
        carry,
        {"preds": later_logits.argmax(dim=-1), "logits": later_logits},
        timestep=250,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=halfway,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert later[halfway != model.config.mask_token_id].equal(
        halfway[halfway != model.config.mask_token_id]
    )
    assert (~later.eq(model.config.mask_token_id)).sum(dim=1).tolist() == [12, 12]

    terminal_logits = torch.zeros_like(logits)
    terminal_logits[..., 3] = 5
    _, terminal = model.update_drm_eval_carry(
        carry,
        {"preds": terminal_logits.argmax(dim=-1), "logits": terminal_logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=later,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert not terminal.eq(model.config.mask_token_id).any()
    assert terminal[later != model.config.mask_token_id].equal(
        later[later != model.config.mask_token_id]
    )


def test_drm_eval_monotonic_rule_is_validated_and_exclusive() -> None:
    invalid = _config(route_loop=False)
    invalid.diffusion_inference_monotonic_rule = "entropy"
    with pytest.raises(ValueError, match="none, confidence, or margin"):
        RecursiveReasoningModel(invalid.model_dump())

    conflicting = _config(route_loop=False)
    conflicting.diffusion_inference_monotonic_rule = "margin"
    conflicting.diffusion_inference_confidence_masking = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        RecursiveReasoningModel(conflicting.model_dump())


def test_drm_eval_tau_budget_monotonically_commits_and_preserves_cells() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_tau_budget = True
    config.diffusion_inference_tau_threshold = 0.9
    config.diffusion_inference_tau_budget_multiplier = 1.0
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full_like(
        batch["labels"], model.config.mask_token_id, dtype=torch.int32
    )
    current_grid[:, 0] = 7

    logits = torch.zeros(
        (*batch["labels"].shape, model.config.vocab_size),
    )
    logits[:, 1, :] = -20.0
    logits[:, 1, 2] = 8.0
    predictions = logits.argmax(dim=-1)

    _, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    # An already committed value is immutable; at least one masked cell makes
    # progress and the high-confidence second cell is committed to token 2.
    assert next_grid[:, 0].eq(7).all()
    assert next_grid[:, 1].eq(2).all()
    assert next_grid.dtype == torch.int32
    assert (next_grid == model.config.mask_token_id).sum() < (
        current_grid == model.config.mask_token_id
    ).sum()


def test_drm_eval_tau_budget_terminal_boundary_is_mask_free() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_tau_budget = True
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full_like(
        batch["labels"], model.config.mask_token_id, dtype=torch.int32
    )
    logits = torch.randn(*batch["labels"].shape, model.config.vocab_size)

    _, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": logits.argmax(dim=-1), "logits": logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    assert not next_grid.eq(model.config.mask_token_id).any()


def test_drm_eval_bacd_retains_commit_history_and_is_monotonic() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_bacd = True
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full_like(
        batch["labels"], model.config.mask_token_id, dtype=torch.int32
    )
    current_grid[:, 0] = 7
    decoder_state: dict[str, torch.Tensor] = {}

    logits = torch.zeros(
        (*batch["labels"].shape, model.config.vocab_size),
    )
    logits[:, 1, :] = -20.0
    logits[:, 1, 2] = 8.0
    predictions = logits.argmax(dim=-1)
    _, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )

    assert next_grid[:, 0].eq(7).all()
    assert next_grid[:, 1].eq(2).all()
    assert next_grid.dtype == torch.int32
    assert decoder_state["bacd_confidence_count"].ge(1).all()
    assert decoder_state["bacd_confidence_sum"].gt(0).all()
    assert decoder_state["bacd_last_threshold"].eq(0.9).all()

    # A second boundary preserves both old commits and the accumulated
    # confidence history instead of recomputing history from current logits.
    _, later_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=250,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=next_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert later_grid[:, 0].eq(7).all()
    assert later_grid[:, 1].eq(2).all()
    assert (later_grid == model.config.mask_token_id).sum() < (
        next_grid == model.config.mask_token_id
    ).sum()


def test_drm_eval_entropy_budget_recomputes_low_entropy_set() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_entropy_budget = True
    config.diffusion_inference_entropy_budget_value = 0.1
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full_like(
        batch["labels"], model.config.mask_token_id, dtype=torch.int32
    )
    current_grid[:, 0] = 7

    logits = torch.full(
        (*batch["labels"].shape, model.config.vocab_size),
        -30.0,
    )
    logits[..., 1] = 30.0
    predictions = logits.argmax(dim=-1)
    _, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    # The entropy sampler is revocable rather than monotonic: an old token is
    # replaced by the current low-entropy sample just like every other cell.
    assert next_grid.eq(1).all()
    assert next_grid.dtype == torch.int32


def test_drm_eval_entropy_budget_terminal_boundary_is_mask_free() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_entropy_budget = True
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current_grid = torch.full_like(
        batch["labels"], model.config.mask_token_id, dtype=torch.int32
    )
    logits = torch.randn(*batch["labels"].shape, model.config.vocab_size)

    _, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": logits.argmax(dim=-1), "logits": logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current_grid,
        return_grid_tokens=True,
    )

    assert not next_grid.eq(model.config.mask_token_id).any()
    assert next_grid.dtype == torch.int32
    logits[..., model.config.mask_token_id] = -torch.inf
    torch.testing.assert_close(
        next_grid, logits.argmax(dim=-1).to(next_grid.dtype)
    )


def test_drm_eval_running_confidence_can_revoke_old_commit() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_running_confidence_remasking = True
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current = torch.full_like(batch["labels"], model.config.mask_token_id)
    decoder_state: dict[str, torch.Tensor] = {}

    # The first boundary fills every masked cell, then keeps the eight cells
    # with the highest confidence. Positions 8..15 are therefore committed.
    first_logits = torch.zeros(*current.shape, model.config.vocab_size)
    first_logits[..., 1] = torch.arange(16, dtype=torch.float32) + 0.1
    _, first_grid = model.update_drm_eval_carry(
        carry,
        {"preds": first_logits.argmax(dim=-1), "logits": first_logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert first_grid[:, :8].eq(model.config.mask_token_id).all()
    assert first_grid[:, 8:].eq(1).all()
    old_confidence = decoder_state["rcr_running_confidence"][:, 8].clone()

    # Only currently masked cells get fresh values/confidences. Their very
    # high confidence pushes the four weakest old commits (8..11) back into
    # MASK even though the current model call prefers token 2 everywhere.
    second_logits = torch.zeros_like(first_logits)
    second_logits[..., 2] = 30.0
    _, second_grid = model.update_drm_eval_carry(
        carry,
        {"preds": second_logits.argmax(dim=-1), "logits": second_logits},
        timestep=250,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=first_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert second_grid[:, :8].eq(2).all()
    assert second_grid[:, 8:12].eq(model.config.mask_token_id).all()
    assert second_grid[:, 12:].eq(1).all()
    torch.testing.assert_close(
        decoder_state["rcr_running_confidence"][:, 8], old_confidence
    )
    assert decoder_state["rcr_last_reedited"].eq(4).all()

    # The terminal call fills outstanding masks while retaining surviving
    # earlier commits, so the deployed boundary contains no latent MASK.
    terminal_logits = torch.zeros_like(first_logits)
    terminal_logits[..., 3] = 30.0
    _, terminal_grid = model.update_drm_eval_carry(
        carry,
        {"preds": terminal_logits.argmax(dim=-1), "logits": terminal_logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=second_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert not terminal_grid.eq(model.config.mask_token_id).any()
    assert terminal_grid[:, :8].eq(2).all()
    assert terminal_grid[:, 8:12].eq(3).all()
    assert terminal_grid[:, 12:].eq(1).all()


def test_drm_eval_spatial_frontier_grows_from_component_seed() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_spatial_frontier = True
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current = torch.full_like(batch["labels"], model.config.mask_token_id)
    decoder_state: dict[str, torch.Tensor] = {}

    logits = torch.zeros(*current.shape, model.config.vocab_size)
    logits[..., 1] = 0.1 + torch.arange(16, dtype=torch.float32) / 8.0
    predictions = logits.argmax(dim=-1)
    _, first_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert first_grid.ne(model.config.mask_token_id).sum(dim=1).eq(8).all()
    assert decoder_state["spatial_frontier_last_keep_count"].eq(8).all()
    assert decoder_state["spatial_frontier_last_seed_count"].eq(1).all()
    # Highest confidence is the bottom-right seed. Chebyshev growth fills its
    # local neighbourhood before reaching the opposite corner.
    assert first_grid[:, 15].eq(1).all()
    assert first_grid[:, 0].eq(model.config.mask_token_id).all()

    _, later_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=250,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=first_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert later_grid.ne(model.config.mask_token_id).sum(dim=1).eq(12).all()
    assert ((first_grid != model.config.mask_token_id) & (later_grid == model.config.mask_token_id)).sum() == 0

    _, terminal_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=later_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert not terminal_grid.eq(model.config.mask_token_id).any()


def test_drm_eval_spatial_frontier_configuration_fails_closed() -> None:
    missing_state = _config(route_loop=False)
    missing_state.diffusion_inference_spatial_frontier = True
    model = RecursiveReasoningModel(missing_state.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    logits = torch.zeros(*batch["labels"].shape, model.config.vocab_size)
    with pytest.raises(ValueError, match="persistent decoder state"):
        model.update_drm_eval_carry(
            carry,
            {"preds": logits.argmax(dim=-1), "logits": logits},
            timestep=500,
            mask_token_id=model.config.mask_token_id,
            puzzle_prefix=model.get_drm_eval_puzzle_prefix(carry),
            current_grid_tokens=torch.full_like(
                batch["labels"], model.config.mask_token_id
            ),
            return_grid_tokens=True,
        )

    conflicting = _config(route_loop=False)
    conflicting.diffusion_inference_spatial_frontier = True
    conflicting.diffusion_inference_confidence_masking = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        RecursiveReasoningModel(conflicting.model_dump())


def test_drm_eval_swd_penalizes_temporally_unstable_cells() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_stability_weighted_decoding = True
    config.diffusion_inference_stability_penalty = 5.0
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    prefix = model.get_drm_eval_puzzle_prefix(carry)
    current = torch.full_like(batch["labels"], model.config.mask_token_id)
    decoder_state: dict[str, torch.Tensor] = {}

    first_logits = torch.zeros(*current.shape, model.config.vocab_size)
    first_logits[..., 1] = 4.0
    _, first_grid = model.update_drm_eval_carry(
        carry,
        {"preds": first_logits.argmax(dim=-1), "logits": first_logits},
        timestep=500,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert decoder_state["swd_previous_probabilities"].shape == first_logits.shape

    second_logits = first_logits.clone()
    second_logits[:, 0, 1] = 0.0
    second_logits[:, 0, 2] = 6.0
    _, second_grid = model.update_drm_eval_carry(
        carry,
        {"preds": second_logits.argmax(dim=-1), "logits": second_logits},
        timestep=250,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=first_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )

    assert decoder_state["swd_last_instability"][:, 0].gt(
        decoder_state["swd_last_instability"][:, 1]
    ).all()
    assert decoder_state["swd_last_scores"][:, 0].lt(
        decoder_state["swd_last_scores"][:, 1]
    ).all()
    assert second_grid[:, 0].eq(model.config.mask_token_id).all()

    terminal_logits = second_logits.clone()
    _, terminal_grid = model.update_drm_eval_carry(
        carry,
        {"preds": terminal_logits.argmax(dim=-1), "logits": terminal_logits},
        timestep=0,
        mask_token_id=model.config.mask_token_id,
        puzzle_prefix=prefix,
        current_grid_tokens=second_grid,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )
    assert not terminal_grid.eq(model.config.mask_token_id).any()


def test_drm_eval_swd_configuration_fails_closed() -> None:
    missing_state = _config(route_loop=False)
    missing_state.diffusion_inference_stability_weighted_decoding = True
    model = RecursiveReasoningModel(missing_state.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    logits = torch.zeros(*batch["labels"].shape, model.config.vocab_size)
    with pytest.raises(ValueError, match="persistent decoder state"):
        model.update_drm_eval_carry(
            carry,
            {"preds": logits.argmax(dim=-1), "logits": logits},
            timestep=500,
            mask_token_id=model.config.mask_token_id,
            puzzle_prefix=model.get_drm_eval_puzzle_prefix(carry),
            current_grid_tokens=torch.full_like(
                batch["labels"], model.config.mask_token_id
            ),
            return_grid_tokens=True,
        )

    conflicting = _config(route_loop=False)
    conflicting.diffusion_inference_stability_weighted_decoding = True
    conflicting.diffusion_inference_confidence_masking = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        RecursiveReasoningModel(conflicting.model_dump())


def test_drm_eval_running_confidence_configuration_fails_closed() -> None:
    missing_state_config = _config(route_loop=False)
    missing_state_config.diffusion_inference_running_confidence_remasking = True
    model = RecursiveReasoningModel(missing_state_config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    logits = torch.zeros(*batch["labels"].shape, model.config.vocab_size)
    with pytest.raises(ValueError, match="persistent decoder state"):
        model.update_drm_eval_carry(
            carry,
            {"preds": logits.argmax(dim=-1), "logits": logits},
            timestep=500,
            mask_token_id=model.config.mask_token_id,
            puzzle_prefix=model.get_drm_eval_puzzle_prefix(carry),
            current_grid_tokens=torch.full_like(
                batch["labels"], model.config.mask_token_id
            ),
            return_grid_tokens=True,
        )

    conflicting = _config(route_loop=False)
    conflicting.diffusion_inference_running_confidence_remasking = True
    conflicting.diffusion_inference_confidence_masking = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        RecursiveReasoningModel(conflicting.model_dump())


def test_stateful_drm_boundary_grid_replaces_discrete_metrics_only() -> None:
    batch = _batch()
    raw_predictions = torch.zeros_like(batch["labels"])
    deployed_predictions = batch["labels"].clone()
    predictions = {
        "preds": raw_predictions,
        "logits": torch.randn(*batch["labels"].shape, 13),
        "q_halt_logits": torch.ones(batch["labels"].shape[0]),
    }
    metrics = {
        "count": torch.tensor(2),
        "accuracy": torch.tensor(0.0),
        "exact_accuracy": torch.tensor(0),
        "shape_accuracy": torch.tensor(0),
        "q_halt_accuracy": torch.tensor(0),
        "lm_loss": torch.tensor(7.0),
    }

    updated_metrics, updated_predictions = _replace_drm_discrete_readout_metrics(
        metrics,
        predictions,
        batch,
        deployed_predictions,
    )

    torch.testing.assert_close(updated_predictions["preds"], deployed_predictions)
    assert updated_metrics["accuracy"].item() == 2.0
    assert updated_metrics["exact_accuracy"].item() == 2
    assert updated_metrics["shape_accuracy"].item() == 2
    assert updated_metrics["q_halt_accuracy"].item() == 2
    assert updated_metrics["lm_loss"].item() == 7.0
    assert updated_metrics["pre_boundary_accuracy"].item() == 0.0


def test_drm_eval_iddm_lambda_one_matches_random_remasking() -> None:
    baseline = RecursiveReasoningModel(_config(route_loop=False).model_dump())
    iddm_config = _config(route_loop=False)
    iddm_config.diffusion_inference_iddm = True
    iddm_config.diffusion_inference_iddm_lambda = 1.0
    iddm = RecursiveReasoningModel(iddm_config.model_dump())
    baseline.eval()
    iddm.eval()
    batch = _batch()
    predictions = torch.randint(0, 12, batch["labels"].shape)
    logits = torch.zeros(*predictions.shape, 13)
    current = torch.full_like(predictions, 12)

    baseline_carry = baseline.initial_carry(batch)
    torch.manual_seed(82011)
    _, historical_grid = baseline.update_drm_eval_carry(
        baseline_carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=12,
        puzzle_prefix=baseline.get_drm_eval_puzzle_prefix(baseline_carry),
        current_grid_tokens=current,
        return_grid_tokens=True,
    )
    iddm_carry = iddm.initial_carry(batch)
    decoder_state: dict[str, torch.Tensor] = {}
    torch.manual_seed(82011)
    _, iddm_grid = iddm.update_drm_eval_carry(
        iddm_carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=12,
        puzzle_prefix=iddm.get_drm_eval_puzzle_prefix(iddm_carry),
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )

    torch.testing.assert_close(iddm_grid, historical_grid, rtol=0, atol=0)
    assert decoder_state["iddm_last_stay_weight"] == 0.0
    assert decoder_state["iddm_last_prior_weight"] == 0.5
    assert decoder_state["iddm_last_flip_weight"] == 0.5


def test_drm_eval_iddm_lambda_zero_interpolates_stay_and_flip() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_iddm = True
    config.diffusion_inference_iddm_lambda = 0.0
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    current = torch.full_like(batch["labels"], 7)
    predictions = torch.full_like(batch["labels"], 2)
    logits = torch.zeros(*predictions.shape, 13)
    fixed_noise = torch.cat(
        (
            torch.full((2, 8), 0.25),
            torch.full((2, 8), 0.75),
        ),
        dim=1,
    )
    model.core.masking_scheduler.get_noise = lambda _labels, device: fixed_noise.to(
        device
    )
    decoder_state: dict[str, torch.Tensor] = {}

    _, next_grid = model.update_drm_eval_carry(
        carry,
        {"preds": predictions, "logits": logits},
        timestep=500,
        mask_token_id=12,
        puzzle_prefix=model.get_drm_eval_puzzle_prefix(carry),
        current_grid_tokens=current,
        decoder_state=decoder_state,
        return_grid_tokens=True,
    )

    assert next_grid[:, :8].eq(7).all()
    assert next_grid[:, 8:].eq(2).all()
    assert decoder_state["iddm_last_stay_weight"] == 0.5
    assert decoder_state["iddm_last_prior_weight"] == 0.0
    assert decoder_state["iddm_last_flip_weight"] == 0.5


def test_drm_eval_iddm_rejects_reverse_clock_motion() -> None:
    config = _config(route_loop=False)
    config.diffusion_inference_iddm = True
    model = RecursiveReasoningModel(config.model_dump())
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    predictions = torch.ones_like(batch["labels"])
    logits = torch.zeros(*predictions.shape, 13)
    current = torch.full_like(predictions, 12)
    decoder_state: dict[str, torch.Tensor] = {"iddm_previous_mask_ratio": 0.25}

    with pytest.raises(ValueError, match="nonincreasing mask ratio"):
        model.update_drm_eval_carry(
            carry,
            {"preds": predictions, "logits": logits},
            timestep=500,
            mask_token_id=12,
            puzzle_prefix=model.get_drm_eval_puzzle_prefix(carry),
            current_grid_tokens=current,
            decoder_state=decoder_state,
            return_grid_tokens=True,
        )


def test_drm_eval_iddm_configuration_fails_closed() -> None:
    invalid_lambda = _config(route_loop=False)
    invalid_lambda.diffusion_inference_iddm_lambda = 1.01
    with pytest.raises(ValueError, match="iddm_lambda must be in"):
        RecursiveReasoningModel(invalid_lambda.model_dump())

    conflicting = _config(route_loop=False)
    conflicting.diffusion_inference_iddm = True
    conflicting.diffusion_inference_entropy_budget = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        RecursiveReasoningModel(conflicting.model_dump())


def test_learned_route_loop_full_training_backward() -> None:
    model = ACTLossHeadV2(
        RecursiveReasoningModel(_config(route_loop=True).model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    model.train()
    batch = _batch()
    carry = model.initial_carry(batch)

    _, loss, metrics, _, _ = model(
        carry=carry,
        batch=batch,
        return_keys=(),
    )
    loss.backward()

    first_ffn = model.model.core.recurrent_block.layers[0].mlp
    assert any(
        expert.up.weight.grad is not None for expert in first_ffn.experts
    )
    assert first_ffn.local_router.weight.grad is not None
    assert torch.isfinite(loss)
    assert "route_loop_aux_loss" in metrics
