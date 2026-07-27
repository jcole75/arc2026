from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.losses import ACTLossHeadV2
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
    RoutedRecurrentBlock,
)
from pretrain import (
    TrainState,
    _routed_tournament_margin_weights,
    _routed_tournament_targets,
    _compact_fixed_routed_expert_to_dense,
    _upgrade_dense_checkpoint_to_routed,
    attach_routed_tournament_targets,
    replay_routed_router_head,
)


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


def test_soft_one_hot_pair_route_matches_hard_pair_route() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    )
    block = RoutedRecurrentBlock(config)
    block.eval()
    core = RecursiveReasoningCore(config)
    hidden = torch.randn(4, 17, 32)
    injection = torch.randn_like(hidden)
    routes = torch.tensor([0, 1, 4, 5], dtype=torch.long)
    weights = torch.nn.functional.one_hot(
        routes,
        num_classes=block.num_routes,
    ).to(torch.float32)

    hard = block(
        hidden,
        injection,
        route_indices=routes,
        cos_sin=core.rotary_emb(),
    )
    soft = block(
        hidden,
        injection,
        route_indices=routes,
        route_weights=weights,
        cos_sin=core.rotary_emb(),
    )

    torch.testing.assert_close(soft, hard, rtol=1e-5, atol=1e-6)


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


def test_top2_adapter_eval_scale_changes_only_evaluation_path() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(update={"routed_adapter_eval_scale": 0.0})
    block = RoutedRecurrentBlock(config)
    core = RecursiveReasoningCore(config)
    with torch.no_grad():
        for adapter in block.adapters:
            adapter.up.weight.normal_(std=0.1)
    hidden = torch.randn(2, 17, 32)
    injection = torch.randn_like(hidden)
    routes = torch.tensor([0, 5])

    block.train()
    training_output = block(
        hidden,
        injection,
        route_indices=routes,
        cos_sin=core.rotary_emb(),
    )
    block.eval()
    scale_zero_output = block(
        hidden,
        injection,
        route_indices=routes,
        cos_sin=core.rotary_emb(),
    )
    block.adapter_eval_scale = 1.0
    scale_one_output = block(
        hidden,
        injection,
        route_indices=routes,
        cos_sin=core.rotary_emb(),
    )

    assert not torch.equal(scale_zero_output, scale_one_output)
    torch.testing.assert_close(training_output, scale_one_output)


def test_loss_free_router_bias_balances_hard_learned_routes() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "routed_training_strategy": "balanced_learned",
            "routed_router_bootstrap_steps": 0,
            "routed_router_exploration_prob": 0.0,
            "routed_router_bias_update_rate": 0.6,
        }
    )
    core = RecursiveReasoningCore(config)
    core.train()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    routes, logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=0,
        route_mode=0,
    )

    assert routes.tolist() == [0, 0, 0, 0]
    assert logits.shape == (4, 6)
    assert gains is not None
    torch.testing.assert_close(
        core.router_load_bias,
        torch.tensor([-0.5, 0.1, 0.1, 0.1, 0.1, 0.1]),
    )
    assert "router_load_bias" in core.state_dict()

    # Deployment uses the learned load bias but must not mutate it.
    saved_bias = core.router_load_bias.clone()
    core.eval()
    routes, _logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=0,
        route_mode=0,
    )
    assert routes.tolist() == [1, 1, 1, 1]
    assert gains is None
    torch.testing.assert_close(core.router_load_bias, saved_bias)


def test_capacity_learned_router_enforces_exact_rotating_quotas() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "routed_training_strategy": "capacity_learned",
            "routed_router_bootstrap_steps": 0,
            "routed_router_exploration_prob": 0.0,
        }
    )
    core = RecursiveReasoningCore(config)
    scores = torch.zeros(12, 6)
    scores[:, 0] = torch.arange(12, dtype=torch.float32)

    routes = core._capacity_constrained_routes(scores)

    assert torch.bincount(routes, minlength=6).tolist() == [2, 2, 2, 2, 2, 2]
    assert routes[-2:].tolist() == [0, 0]

    core.router_training_calls.fill_(1)
    rotated_routes = core._capacity_constrained_routes(scores)
    assert torch.bincount(rotated_routes, minlength=6).tolist() == [2, 2, 2, 2, 2, 2]
    assert rotated_routes[-2:].tolist() != [0, 0]


def test_group_capacity_router_keeps_sampled_tasks_coherent() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "routed_training_strategy": "group_capacity_learned",
            "routed_router_bootstrap_steps": 0,
            "routed_router_exploration_prob": 0.0,
        }
    )
    core = RecursiveReasoningCore(config)
    core.train()
    batch = _batch(12)
    batch["puzzle_identifiers"] = torch.arange(6).repeat_interleave(2)
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    routes, _logits, _gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=0,
        route_mode=0,
    )

    assert torch.bincount(routes, minlength=6).tolist() == [2, 2, 2, 2, 2, 2]
    for group in range(6):
        group_routes = routes[batch["puzzle_identifiers"] == group]
        assert torch.unique(group_routes).numel() == 1
    cached_inverse = batch["_routed_capacity_inverse_groups"]
    core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=1,
        route_mode=0,
    )
    assert batch["_routed_capacity_inverse_groups"] is cached_inverse


def test_capacity_learned_router_rejects_batch_granularity() -> None:
    config = _config().model_copy(
        update={
            "routed_training_strategy": "capacity_learned",
            "routed_route_granularity": "batch",
        }
    )
    with pytest.raises(ValueError, match="example-level granularity"):
        RecursiveReasoningCore(config)


def test_capacity_learned_inference_balances_without_rng() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(update={"routed_inference_strategy": "capacity_learned"})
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

    assert torch.bincount(routes, minlength=6).max().item() == 1
    assert core.router_eval_calls.item() == 1
    assert gains is None
    torch.testing.assert_close(torch.random.get_rng_state(), random_state)


def test_group_capacity_inference_balances_tasks_and_keeps_candidates_coherent() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(update={"routed_inference_strategy": "group_capacity_learned"})
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch(12)
    batch["puzzle_identifiers"] = torch.arange(6).repeat_interleave(2)
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    routes, _logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=0,
        route_mode=0,
    )

    assert torch.bincount(routes, minlength=6).tolist() == [2, 2, 2, 2, 2, 2]
    for group in range(6):
        assert torch.unique(routes[batch["puzzle_identifiers"] == group]).numel() == 1
    assert gains is None
    cached_inverse = batch["_routed_inference_inverse_groups"]
    core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=1,
        route_mode=0,
    )
    assert batch["_routed_inference_inverse_groups"] is cached_inverse


def test_balanced_fixed_inference_keeps_candidate_routes_across_steps() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(update={"routed_inference_strategy": "balanced_fixed"})
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    first, _logits, _gains = core._select_routed_layers(
        batch, embeddings, task_prefix, hidden_states=hidden, route_step=0, route_mode=0
    )
    second, _logits, _gains = core._select_routed_layers(
        batch, embeddings, task_prefix, hidden_states=hidden, route_step=1, route_mode=0
    )

    assert first.tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(second, first)
    assert core.router_eval_calls.item() == 0


def test_scheduled_fixed_inference_repeats_weighted_candidate_pattern() -> None:
    config = _config(step_routing=True).model_copy(
        update={
            "routed_inference_strategy": "scheduled_fixed",
            "routed_inference_fixed_schedule": (2, 2, 2, 0, 1),
        }
    )
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch(batch_size=7)
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    first, logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=0,
        route_mode=0,
    )
    second, _logits, _gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=1,
        route_mode=0,
    )

    assert first.tolist() == [2, 2, 2, 0, 1, 2, 2]
    torch.testing.assert_close(second, first)
    assert torch.count_nonzero(logits).item() == 0
    assert gains is None
    assert core.router_eval_calls.item() == 0


def test_centered_learned_inference_removes_global_route_bias() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(update={"routed_inference_strategy": "centered_learned"})
    core = RecursiveReasoningCore(config)
    core.eval()
    with torch.no_grad():
        core.layer_router[-1].weight.zero_()
        core.layer_router[-1].bias.zero_()
        core.layer_router[-1].bias[5] = 10.0
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    routes, _logits, _gains = core._select_routed_layers(
        batch, embeddings, task_prefix, hidden_states=hidden, route_step=0, route_mode=0
    )

    assert routes.tolist() == [0, 0, 0, 0]


def test_standardized_route_scores_remove_route_offset_and_scale() -> None:
    scores = torch.tensor(
        [
            [2.0, 0.0, -1.0],
            [0.0, 2.0, -1.0],
            [-2.0, 0.0, 1.0],
            [0.0, -2.0, 1.0],
        ]
    )
    transformed = scores * torch.tensor([10.0, 0.5, 3.0]) + torch.tensor(
        [100.0, -20.0, 7.0]
    )

    standardized = RecursiveReasoningCore._standardized_route_scores(scores)
    transformed_standardized = RecursiveReasoningCore._standardized_route_scores(
        transformed
    )

    torch.testing.assert_close(standardized, transformed_standardized)
    assert standardized.argmax(dim=-1).tolist() == [0, 1, 2, 2]


def test_supervised_window_standardized_avoids_unsupervised_warmup_logits() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "H_cycles": 3,
            "L_cycles": 4,
            "routed_inference_strategy": "supervised_window_standardized",
        }
    )
    core = RecursiveReasoningCore(config)
    core.eval()
    with torch.no_grad():
        core.layer_router[-1].weight.zero_()
        core.layer_router[-1].bias.zero_()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    warmup, _logits, _gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=9,
        route_mode=0,
    )
    supervised, _logits, _gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=10,
        route_mode=0,
    )

    assert warmup.tolist() == [0, 1, 2, 3]
    assert supervised.tolist() == [0, 0, 0, 0]


def test_supervised_window_sticky_standardized_reuses_first_supervised_routes() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "H_cycles": 3,
            "L_cycles": 4,
            "routed_inference_strategy": "supervised_window_sticky_standardized",
        }
    )
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch()
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)
    hidden = torch.randn_like(embeddings)

    first, _logits, _gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=10,
        route_mode=0,
    )
    with torch.no_grad():
        core.layer_router[-1].weight.zero_()
        core.layer_router[-1].bias.zero_()
    later, _logits, _gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=hidden,
        route_step=11,
        route_mode=0,
    )

    torch.testing.assert_close(later, first)


def test_supervised_window_group_warmup_keeps_puzzle_candidates_together() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "H_cycles": 3,
            "L_cycles": 4,
            "routed_inference_strategy": (
                "supervised_window_group_warmup_standardized"
            ),
        }
    )
    core = RecursiveReasoningCore(config)
    core.eval()
    batch = _batch()
    batch["puzzle_identifiers"] = torch.tensor([5, 5, 9, 9])
    task_prefix = core.encode_task(batch)
    assert task_prefix is not None
    embeddings = core._embed_inputs(batch["inputs"], task_prefix)

    routes, logits, gains = core._select_routed_layers(
        batch,
        embeddings,
        task_prefix,
        hidden_states=torch.randn_like(embeddings),
        route_step=0,
        route_mode=0,
    )

    assert routes.tolist() == [0, 0, 1, 1]
    assert torch.count_nonzero(logits).item() == 0
    assert gains is None


def test_dense_two_layer_checkpoint_upgrades_to_routed_shared_expert() -> None:
    routed_config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    )
    dense_config = routed_config.model_copy(
        update={
            "routed_num_experts": 0,
            "routed_step_routing": False,
            "routed_intermediate_loss_weight": 0.0,
        }
    )
    dense = ACTLossHeadV2(
        RecursiveReasoningModel(dense_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    routed = ACTLossHeadV2(
        RecursiveReasoningModel(routed_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )

    upgraded = _upgrade_dense_checkpoint_to_routed(dense.state_dict(), routed)
    routed.load_state_dict(upgraded)

    routed_state = routed.state_dict()
    dense_state = dense.state_dict()
    for suffix in (
        "self_attn.qkv_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_up_proj.weight",
        "mlp.down_proj.weight",
    ):
        torch.testing.assert_close(
            routed_state[f"model.core.recurrent_block.anchor.{suffix}"],
            dense_state[f"model.core.recurrent_block.layers.0.{suffix}"],
        )
        torch.testing.assert_close(
            routed_state[f"model.core.recurrent_block.experts.0.{suffix}"],
            dense_state[f"model.core.recurrent_block.layers.1.{suffix}"],
        )
    assert torch.count_nonzero(
        routed_state["model.core.recurrent_block.adapters.0.up.weight"]
    ).item() == 0
    assert torch.count_nonzero(
        routed_state["model.core.router_load_bias"]
    ).item() == 0

    dense.eval()
    routed.eval()
    dense_batch = _batch()
    routed_batch = dict(dense_batch)
    routed_batch["routed_layer_indices"] = torch.zeros(
        dense_batch["inputs"].shape[0],
        routed_config.H_cycles * (routed_config.L_cycles + 1),
        dtype=torch.long,
    )
    torch.manual_seed(123)
    dense_carry = dense.initial_carry(dense_batch)
    torch.manual_seed(123)
    routed_carry = routed.initial_carry(routed_batch)
    with torch.no_grad():
        _dense_carry, _dense_loss, _dense_metrics, dense_outputs, _dense_done = dense(
            carry=dense_carry,
            batch=dense_batch,
            return_keys=("logits",),
        )
        _routed_carry, _routed_loss, _routed_metrics, routed_outputs, _routed_done = routed(
            carry=routed_carry,
            batch=routed_batch,
            return_keys=("logits",),
        )
    assert dense_outputs is not None and routed_outputs is not None
    torch.testing.assert_close(
        routed_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )


def test_dense_two_layer_checkpoint_clones_every_full_routed_expert() -> None:
    routed_config = _config(
        execution_mode="single",
        num_experts=3,
        step_routing=True,
    )
    dense_config = routed_config.model_copy(
        update={
            "routed_num_experts": 0,
            "routed_step_routing": False,
            "routed_intermediate_loss_weight": 0.0,
        }
    )
    dense = ACTLossHeadV2(
        RecursiveReasoningModel(dense_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    routed = ACTLossHeadV2(
        RecursiveReasoningModel(routed_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )

    upgraded = _upgrade_dense_checkpoint_to_routed(dense.state_dict(), routed)
    routed.load_state_dict(upgraded)

    routed_state = routed.state_dict()
    dense_state = dense.state_dict()
    for suffix in (
        "self_attn.qkv_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_up_proj.weight",
        "mlp.down_proj.weight",
    ):
        source = dense_state[f"model.core.recurrent_block.layers.1.{suffix}"]
        for expert_index in range(3):
            torch.testing.assert_close(
                routed_state[
                    f"model.core.recurrent_block.experts.{expert_index}.{suffix}"
                ],
                source,
            )

    dense.eval()
    routed.eval()
    dense_batch = _batch()
    for expert_index in range(3):
        routed_batch = dict(dense_batch)
        routed_batch["routed_layer_indices"] = torch.full(
            (
                dense_batch["inputs"].shape[0],
                routed_config.H_cycles * (routed_config.L_cycles + 1),
            ),
            expert_index,
            dtype=torch.long,
        )
        torch.manual_seed(123)
        dense_carry = dense.initial_carry(dense_batch)
        torch.manual_seed(123)
        routed_carry = routed.initial_carry(routed_batch)
        with torch.no_grad():
            _, _, _, dense_outputs, _ = dense(
                carry=dense_carry,
                batch=dense_batch,
                return_keys=("logits",),
            )
            _, _, _, routed_outputs, _ = routed(
                carry=routed_carry,
                batch=routed_batch,
                return_keys=("logits",),
            )
        assert dense_outputs is not None and routed_outputs is not None
        torch.testing.assert_close(
            routed_outputs["logits"],
            dense_outputs["logits"],
            rtol=0,
            atol=0,
        )


def test_fixed_full_expert_compacts_to_exact_dense_interlayer_bias() -> None:
    routed_config = _config(
        execution_mode="single",
        num_experts=3,
        step_routing=True,
    )
    dense_config = routed_config.model_copy(
        update={
            "routed_num_experts": 0,
            "routed_step_routing": False,
            "routed_intermediate_loss_weight": 0.0,
            "routed_forced_expert": -1,
            "recurrent_interlayer_bias": True,
        }
    )
    routed = ACTLossHeadV2(
        RecursiveReasoningModel(routed_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    dense = ACTLossHeadV2(
        RecursiveReasoningModel(dense_config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    with torch.no_grad():
        routed.model.core.recurrent_block.route_embeddings.normal_(std=0.1)
    compacted = _compact_fixed_routed_expert_to_dense(
        routed.state_dict(), expert_index=2
    )
    dense.load_state_dict(compacted)

    routed.eval()
    dense.eval()
    batch = _batch()
    routed_batch = dict(batch)
    routed_batch["routed_layer_indices"] = torch.full(
        (
            batch["inputs"].shape[0],
            routed_config.H_cycles * (routed_config.L_cycles + 1),
        ),
        2,
        dtype=torch.long,
    )
    torch.manual_seed(456)
    routed_carry = routed.initial_carry(routed_batch)
    torch.manual_seed(456)
    dense_carry = dense.initial_carry(batch)
    with torch.no_grad():
        _, _, _, routed_outputs, _ = routed(
            carry=routed_carry,
            batch=routed_batch,
            return_keys=("logits",),
        )
        _, _, _, dense_outputs, _ = dense(
            carry=dense_carry,
            batch=batch,
            return_keys=("logits",),
        )
    assert routed_outputs is not None and dense_outputs is not None
    torch.testing.assert_close(
        dense_outputs["logits"], routed_outputs["logits"], rtol=0, atol=0
    )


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


def test_soft_supervised_window_runs_full_recursive_inference() -> None:
    config = _config(
        execution_mode="top2_adapters",
        num_experts=4,
        step_routing=True,
    ).model_copy(
        update={
            "routed_inference_strategy": "supervised_window_soft_standardized",
        }
    )
    loss_model = ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )
    loss_model.eval()
    batch = _batch()
    carry = loss_model.initial_carry(batch)

    with torch.no_grad():
        _carry, loss, _metrics, outputs, _done = loss_model(
            carry=carry,
            batch=batch,
            return_keys=("logits", "route_indices", "router_logits"),
        )

    assert outputs is not None
    assert outputs["logits"].shape[:2] == (4, 16)
    assert outputs["route_indices"].shape == (4, 2)
    assert outputs["router_logits"].shape == (4, 2, 6)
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
    assert 0 <= metrics["router_supervision_correct"].item() <= 2
    assert metrics["router_supervision_loss"].item() > 0
    assert metrics["router_route_1_count"].item() == 2
    assert sum(
        metrics[f"router_raw_route_{index}_count"].item()
        for index in range(3)
    ) == 4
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


def test_winner_smoothed_tournament_targets_are_scale_invariant() -> None:
    losses = torch.tensor([[1.0, 2.0, 3.0], [100.0, 99.0, 101.0]])
    config = SimpleNamespace(
        routed_tournament_target_mode="winner_smoothed",
        routed_tournament_label_smoothing=0.1,
        routed_tournament_temperature=0.25,
    )

    targets = _routed_tournament_targets(config=config, losses=losses)

    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(2))
    torch.testing.assert_close(
        targets,
        torch.tensor([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]]),
    )


def test_centered_winner_targets_remove_global_route_offsets() -> None:
    losses = torch.tensor([[0.0, 2.0, 3.0], [1.0, 2.0, 1.0]])
    config = SimpleNamespace(
        routed_tournament_target_mode="centered_winner_smoothed",
        routed_tournament_label_smoothing=0.1,
        routed_tournament_temperature=0.25,
    )

    targets = _routed_tournament_targets(config=config, losses=losses)
    offset_targets = _routed_tournament_targets(
        config=config,
        losses=losses + torch.tensor([10.0, -4.0, 7.0]),
    )

    assert targets.argmax(dim=-1).tolist() == [0, 2]
    torch.testing.assert_close(targets, offset_targets)


def test_balanced_centered_winner_targets_have_exact_rotating_quotas() -> None:
    generator = torch.Generator().manual_seed(7)
    losses = torch.rand(8, 5, 6, generator=generator)
    config = SimpleNamespace(
        routed_tournament_target_mode="balanced_centered_winner_smoothed",
        routed_tournament_label_smoothing=0.1,
        routed_tournament_temperature=0.25,
    )

    targets = _routed_tournament_targets(
        config=config,  # type: ignore[arg-type]
        losses=losses,
        phase=0,
    )
    offset_targets = _routed_tournament_targets(
        config=config,  # type: ignore[arg-type]
        losses=losses + torch.arange(6, dtype=torch.float32) * 10,
        phase=0,
    )
    rotated = _routed_tournament_targets(
        config=config,  # type: ignore[arg-type]
        losses=losses,
        phase=1,
    )

    counts = torch.bincount(targets.argmax(dim=-1).flatten(), minlength=6)
    rotated_counts = torch.bincount(
        rotated.argmax(dim=-1).flatten(), minlength=6
    )
    assert counts.tolist() == [7, 7, 7, 7, 6, 6]
    assert rotated_counts.tolist() == [6, 7, 7, 7, 7, 6]
    torch.testing.assert_close(targets, offset_targets)
    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(8, 5))


def test_tournament_margin_weights_focus_clear_centered_winners() -> None:
    losses = torch.tensor(
        [
            [[0.0, 2.0, 4.0], [1.0, 1.1, 3.0]],
            [[2.0, 0.0, 4.0], [1.0, 0.9, 3.0]],
        ]
    )
    config = SimpleNamespace(
        routed_tournament_target_mode="centered_winner_smoothed"
    )
    targets = _routed_tournament_targets(
        losses,
        SimpleNamespace(
            routed_tournament_target_mode="centered_winner_smoothed",
            routed_tournament_label_smoothing=0.1,
        ),
    )

    weights = _routed_tournament_margin_weights(  # type: ignore[arg-type]
        losses,
        targets,
        config,
    )

    assert weights.shape == (2, 2)
    torch.testing.assert_close(weights.mean(), torch.tensor(1.0))
    assert torch.all(weights > 0)
    assert weights[:, 0].mean() > weights[:, 1].mean()


def test_balanced_margin_weights_downweight_quota_forced_labels() -> None:
    losses = torch.tensor(
        [
            [0.0, 3.0],
            [0.1, 2.0],
        ]
    )
    targets = torch.tensor(
        [
            [0.9, 0.1],
            [0.9, 0.1],
        ]
    )
    config = SimpleNamespace(
        routed_tournament_target_mode="balanced_centered_winner_smoothed"
    )

    weights = _routed_tournament_margin_weights(  # type: ignore[arg-type]
        losses,
        targets,
        config,
    )

    assert weights[0] > weights[1]
    torch.testing.assert_close(weights.mean(), torch.tensor(1.0))


def test_balanced_margin_weights_preserve_equal_per_route_mass() -> None:
    generator = torch.Generator().manual_seed(11)
    losses = torch.rand(12, 5, 6, generator=generator)
    config = SimpleNamespace(
        routed_tournament_target_mode="balanced_centered_winner_smoothed",
        routed_tournament_label_smoothing=0.1,
    )
    targets = _routed_tournament_targets(
        losses,
        config,  # type: ignore[arg-type]
    )

    weights = _routed_tournament_margin_weights(  # type: ignore[arg-type]
        losses,
        targets,
        config,
    )
    winners = targets.argmax(dim=-1)
    route_means = torch.stack(
        [weights[winners == route].mean() for route in range(6)]
    )

    torch.testing.assert_close(route_means, torch.ones(6))


def test_router_replay_reduces_supervision_loss_without_trunk_forward() -> None:
    router = torch.nn.Linear(4, 3)
    optimizer = torch.optim.Adam(router.parameters(), lr=0.05)
    router_inputs = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ]
    )
    batch = {
        "routed_router_targets": torch.eye(3),
        "routed_router_target_mask": torch.ones(3, dtype=torch.bool),
    }
    config = SimpleNamespace(routed_router_supervision_weight=1.0)
    with torch.no_grad():
        initial_loss = -(
            batch["routed_router_targets"]
            * torch.log_softmax(router(router_inputs), dim=-1)
        ).sum()

    metrics = replay_routed_router_head(
        layer_router=router,
        router_inputs=router_inputs,
        batch=batch,
        model_config=config,
        optimizers=(optimizer,),
        global_batch_size=3,
        replay_steps=16,
    )

    with torch.no_grad():
        final_loss = -(
            batch["routed_router_targets"]
            * torch.log_softmax(router(router_inputs), dim=-1)
        ).sum()
    assert final_loss < initial_loss
    assert metrics["router_replay_correct"].item() == 3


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
