from __future__ import annotations

import torch

from models.losses import ACTLossHeadV2
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningModel,
)
from models.route_loop import RouteLoopContext, SparseRoutedSwiGLU
from pretrain import _upgrade_dense_checkpoint_to_route_loop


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
