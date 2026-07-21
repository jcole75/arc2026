from __future__ import annotations

from types import SimpleNamespace

import torch

from models.losses import ACTLossHeadV2
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
    RoutedRecurrentBlock,
)
from pretrain import TrainState, attach_routed_tournament_targets


def _config(
    *,
    shared_experts: bool = False,
    granularity: str = "example",
    execution_mode: str = "single",
    num_experts: int = 3,
    step_routing: bool = False,
) -> RecursiveReasoningConfig:
    return RecursiveReasoningConfig(
        batch_size=4,
        seq_len=16,
        num_puzzle_identifiers=1,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=1,
        L_cycles=1,
        H_layers=0,
        L_layers=(
            2
            if execution_mode in {"single", "top2_adapters"}
            else num_experts
        ),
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
        routed_num_experts=num_experts,
        routed_execution_mode=execution_mode,
        routed_training_strategy="learned",
        routed_route_granularity=granularity,
        routed_router_bootstrap_steps=10,
        routed_router_exploration_prob=0.0,
        routed_expert_weight_sharing=(
            shared_experts or execution_mode == "top2_adapters"
        ),
        routed_adapter_rank=4,
        routed_step_routing=step_routing,
        routed_intermediate_loss_weight=0.1 if step_routing else 0.0,
    )


def _batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    inputs = torch.randint(0, 12, (batch_size, 16))
    labels = torch.randint(0, 12, (batch_size, 16))
    return {
        "inputs": inputs,
        "labels": labels,
        "puzzle_identifiers": torch.zeros(batch_size, dtype=torch.long),
        "support_inputs": torch.randint(0, 12, (batch_size, 2, 16)),
        "support_labels": torch.randint(0, 12, (batch_size, 2, 16)),
        "support_mask": torch.ones(batch_size, 2, dtype=torch.bool),
    }


def _has_gradient(module: torch.nn.Module) -> bool:
    return any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad).item()
        for parameter in module.parameters()
    )


def test_full_routed_block_only_updates_selected_expert() -> None:
    config = _config()
    block = RoutedRecurrentBlock(config)
    hidden = torch.randn(3, 17, 32)
    injection = torch.randn_like(hidden)
    core = RecursiveReasoningCore(config)

    output = block(
        hidden,
        injection,
        route_indices=torch.ones(3, dtype=torch.long),
        cos_sin=core.rotary_emb(),
    )
    output.sum().backward()

    assert len(block.experts) == 3
    assert _has_gradient(block.anchor)
    assert not _has_gradient(block.experts[0])
    assert _has_gradient(block.experts[1])
    assert not _has_gradient(block.experts[2])


def test_weight_shared_experts_start_functionally_identical() -> None:
    config = _config(shared_experts=True)
    block = RoutedRecurrentBlock(config)
    hidden = torch.randn(1, 17, 32).expand(2, -1, -1).clone()
    injection = torch.randn(1, 17, 32).expand(2, -1, -1).clone()
    core = RecursiveReasoningCore(config)

    output = block(
        hidden,
        injection,
        route_indices=torch.tensor([0, 1]),
        cos_sin=core.rotary_emb(),
    )

    assert len(block.experts) == 1
    assert len(block.adapters) == 3
    torch.testing.assert_close(output[0], output[1], rtol=0, atol=0)


def test_leave_one_out_block_updates_every_non_omitted_expert() -> None:
    config = _config(execution_mode="leave_one_out", num_experts=4)
    block = RoutedRecurrentBlock(config)
    hidden = torch.randn(3, 17, 32)
    injection = torch.randn_like(hidden)
    core = RecursiveReasoningCore(config)

    output = block(
        hidden,
        injection,
        route_indices=torch.full((3,), 2, dtype=torch.long),
        cos_sin=core.rotary_emb(),
    )
    output.sum().backward()

    assert _has_gradient(block.anchor)
    assert _has_gradient(block.experts[0])
    assert _has_gradient(block.experts[1])
    assert not _has_gradient(block.experts[2])
    assert _has_gradient(block.experts[3])


def test_leave_one_out_masks_define_different_submodels() -> None:
    config = _config(execution_mode="leave_one_out", num_experts=4)
    block = RoutedRecurrentBlock(config)
    hidden = torch.randn(1, 17, 32).expand(2, -1, -1).clone()
    injection = torch.randn(1, 17, 32).expand(2, -1, -1).clone()
    core = RecursiveReasoningCore(config)

    output = block(
        hidden,
        injection,
        route_indices=torch.tensor([0, 1]),
        cos_sin=core.rotary_emb(),
    )

    assert not torch.equal(output[0], output[1])


def test_top2_adapter_routes_are_balanced_pairs() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    )
    block = RoutedRecurrentBlock(config)
    assert block.num_routes == 6
    assert block.route_expert_pairs.tolist() == [
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 2],
        [1, 3],
        [2, 3],
    ]
    hidden = torch.randn(2, 17, 32)
    injection = torch.randn_like(hidden)
    core = RecursiveReasoningCore(config)
    output = block(
        hidden,
        injection,
        route_indices=torch.tensor([0, 5]),
        cos_sin=core.rotary_emb(),
    )
    output.sum().backward()
    assert output.shape == hidden.shape
    assert _has_gradient(block.adapters[0])
    assert _has_gradient(block.adapters[1])
    assert _has_gradient(block.adapters[2])
    assert _has_gradient(block.adapters[3])


def test_step_routing_uses_a_pair_schedule_and_intermediate_loss() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    )
    model = RecursiveReasoningModel(config.model_dump())
    loss_model = ACTLossHeadV2(model, loss_type="stablemax_cross_entropy")
    loss_model.train()
    batch = _batch()
    batch["routed_layer_indices"] = torch.tensor(
        [[0, 5], [1, 4], [2, 3], [3, 2]],
        dtype=torch.long,
    )
    carry = loss_model.initial_carry(batch)
    _carry, loss, metrics, outputs, _done = loss_model(
        carry=carry,
        batch=batch,
        return_keys=("route_indices", "router_logits", "intermediate_logits"),
    )
    assert outputs is not None
    assert outputs["route_indices"].shape == (4, 2)
    assert outputs["router_logits"].shape == (4, 2, 6)
    assert outputs["intermediate_logits"].shape[:2] == (4, 1)
    assert metrics["intermediate_lm_loss"].item() > 0
    loss.backward()
    assert model.core.layer_router[-1].weight.grad is not None
    assert torch.isfinite(loss)


def test_batch_random_bootstrap_uses_one_route_and_tracks_calls() -> None:
    config = _config(granularity="batch")
    core = RecursiveReasoningCore(config)
    core.train()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)

    routes, logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
    )

    assert routes.unique().numel() == 1
    assert logits.shape == (4, 3)
    assert gains is not None
    torch.testing.assert_close(gains, torch.ones_like(gains))
    assert core.router_training_calls.item() == 1


def test_forced_expert_overrides_learned_eval_route() -> None:
    config = _config().model_copy(update={"routed_forced_expert": 2})
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)

    routes, _logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
    )

    assert routes.tolist() == [2, 2, 2, 2]
    assert gains is None


def test_learned_eval_route_does_not_advance_random_state() -> None:
    config = _config(granularity="batch")
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    random_state = torch.random.get_rng_state()

    core._select_routed_layers(batch, embeddings, task_prefix)

    torch.testing.assert_close(torch.random.get_rng_state(), random_state)


def test_balanced_random_step_eval_does_not_shift_denoising_rng() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(update={"routed_inference_strategy": "random"})
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)
    random_state = torch.random.get_rng_state()
    routes, _logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=0,
        route_mode=0,
    )
    assert routes.tolist() == [0, 1, 2, 3]
    assert gains is None
    assert core.router_eval_calls.item() == 1
    torch.testing.assert_close(torch.random.get_rng_state(), random_state)


def test_route_override_and_router_auxiliary_backpropagate() -> None:
    config = _config()
    model = RecursiveReasoningModel(config.model_dump())
    loss_model = ACTLossHeadV2(model, loss_type="stablemax_cross_entropy")
    loss_model.train()
    batch = _batch()
    batch["routed_layer_indices"] = torch.tensor([0, 1, 2, 1])
    batch["routed_router_targets"] = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    batch["routed_router_target_mask"] = torch.tensor(
        [True, True, False, False]
    )
    carry = loss_model.initial_carry(batch)

    _carry, loss, metrics, outputs, _done = loss_model(
        carry=carry,
        batch=batch,
        return_keys=("route_indices", "router_logits"),
    )
    loss.backward()

    assert outputs is not None
    assert outputs["route_indices"].tolist() == [0, 1, 2, 1]
    assert "router_aux_loss" in metrics
    assert metrics["router_supervision_count"].item() == 2
    assert metrics["router_supervision_loss"].item() > 0
    assert metrics["router_route_1_count"].item() == 2
    assert model.core.layer_router[-1].weight.grad is not None
    assert torch.isfinite(loss)


def test_counterfactual_tournament_attaches_soft_expert_targets() -> None:
    config = _config()
    model = RecursiveReasoningModel(config.model_dump())
    loss_model = ACTLossHeadV2(model, loss_type="stablemax_cross_entropy")
    loss_model.train()
    batch = _batch()
    train_state = TrainState(
        model=loss_model,
        optimizers=(),
        optimizer_lrs=(),
        carry=None,
        step=32,
        total_steps=100,
    )
    tournament_config = SimpleNamespace(
        routed_tournament_interval=32,
        routed_tournament_warmup_steps=0,
        routed_tournament_batch_size=2,
        routed_tournament_temperature=0.25,
    )

    metrics = attach_routed_tournament_targets(
        tournament_config,  # type: ignore[arg-type]
        train_state,
        batch,
    )

    targets = batch["routed_router_targets"]
    assert targets.shape == (4, 3)
    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(4))
    assert batch["routed_router_target_mask"].tolist() == [True, True, False, False]
    assert metrics["router_tournament_count"].item() == 2
    assert metrics["router_tournament_oracle_gap"].item() >= 0


def test_step_routed_tournament_attaches_per_step_pair_targets() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    )
    model = RecursiveReasoningModel(config.model_dump())
    loss_model = ACTLossHeadV2(model, loss_type="stablemax_cross_entropy")
    loss_model.train()
    batch = _batch()
    train_state = TrainState(
        model=loss_model,
        optimizers=(),
        optimizer_lrs=(),
        carry=None,
        step=32,
        total_steps=100,
    )
    tournament_config = SimpleNamespace(
        routed_tournament_interval=32,
        routed_tournament_warmup_steps=0,
        routed_tournament_batch_size=2,
        routed_tournament_temperature=0.25,
    )
    metrics = attach_routed_tournament_targets(
        tournament_config,  # type: ignore[arg-type]
        train_state,
        batch,
    )
    targets = batch["routed_router_targets"]
    assert targets.shape == (4, 2, 6)
    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(4, 2))
    assert batch["routed_router_target_mask"].tolist() == [
        True,
        True,
        False,
        False,
    ]
    assert batch["routed_router_step_target_mask"].tolist() == [True, True]
    assert metrics["router_tournament_count"].item() == 4
    assert metrics["router_tournament_oracle_gap"].item() >= 0
