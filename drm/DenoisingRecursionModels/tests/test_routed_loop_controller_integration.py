from __future__ import annotations

from types import SimpleNamespace

from models.losses import (
    ACTLossHeadV2,
    routed_loop_controller_auxiliary,
    routed_loop_group_relative_returns,
)
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
)
from pretrain import (
    _attach_routed_loop_policy_uniforms,
    _upgrade_dense_checkpoint_to_routed_loop_controller,
)
import pytest
import torch


CONTROLLER_MODES = ("option_critic", "adaptive_depth", "branching")


def _config(
    *,
    mode: str = "none",
    batch_size: int = 4,
) -> RecursiveReasoningConfig:
    return RecursiveReasoningConfig(
        batch_size=batch_size,
        seq_len=16,
        num_puzzle_identifiers=2,
        vocab_size=13,
        mask_token_id=12,
        H_cycles=2,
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
        routed_loop_controller_mode=mode,
        routed_loop_controller_num_options=3,
        routed_loop_controller_rank=8,
        routed_loop_controller_microsteps=2,
        routed_loop_controller_option_dwell=1,
        routed_loop_controller_temperature=0.8,
        routed_loop_controller_budget_target=0.5,
        routed_loop_controller_balance_weight=0.01,
        routed_loop_controller_z_weight=0.001,
        routed_loop_controller_budget_weight=0.01,
        routed_loop_controller_policy_loss_weight=0.0,
        routed_loop_controller_value_loss_weight=0.0,
        routed_loop_controller_entropy_loss_weight=0.0,
    )


def _batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(123)
    return {
        "inputs": torch.randint(
            0, 12, (batch_size, 16), generator=generator
        ),
        "labels": torch.randint(
            0, 12, (batch_size, 16), generator=generator
        ),
        "puzzle_identifiers": torch.arange(
            batch_size, dtype=torch.long
        )
        // 2,
        "support_inputs": torch.randint(
            0, 12, (batch_size, 2, 16), generator=generator
        ),
        "support_labels": torch.randint(
            0, 12, (batch_size, 2, 16), generator=generator
        ),
        "support_mask": torch.ones(batch_size, 2, dtype=torch.bool),
    }


def _loss_model(config: RecursiveReasoningConfig) -> ACTLossHeadV2:
    return ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )


def _controller_rl_outputs(
    policy_terms: torch.Tensor,
    value_terms: torch.Tensor,
    entropy_terms: torch.Tensor,
) -> dict[str, torch.Tensor]:
    zero = policy_terms.new_zeros(())
    outputs = {
        f"routed_loop_controller_{name}": zero
        for name in (
            "balance_loss",
            "z_loss",
            "budget_loss",
            "entropy",
            "route_margin",
            "mean_depth",
            "continue_rate",
            "halt_rate",
            "reopen_rate",
            "depth_entropy",
            "option_termination_rate",
            "option_termination_entropy",
        )
    }
    outputs.update(
        {
            "routed_loop_controller_calls": policy_terms.new_tensor(1.0),
            "routed_loop_controller_option_load": policy_terms.new_tensor(
                (1.0,)
            ),
            "routed_loop_controller_argmax_option_load": (
                policy_terms.new_tensor((1.0,))
            ),
            "routed_loop_controller_policy_terms": policy_terms,
            "routed_loop_controller_value_terms": value_terms,
            "routed_loop_controller_policy_entropy_terms": entropy_terms,
        }
    )
    return outputs


def _controller_rl_config() -> SimpleNamespace:
    return SimpleNamespace(
        routed_loop_controller_policy_loss_weight=1.0,
        routed_loop_controller_value_loss_weight=1.0,
        routed_loop_controller_entropy_loss_weight=1.0,
    )


def test_controller_config_validation_and_routing_mutual_exclusion() -> None:
    with pytest.raises(ValueError, match="controller_mode"):
        RecursiveReasoningCore(
            _config().model_copy(
                update={"routed_loop_controller_mode": "unknown"}
            )
        )

    for conflicting_update in (
        {"routed_num_experts": 2},
        {"route_loop_num_experts": 2},
    ):
        with pytest.raises(ValueError, match="mutually exclusive"):
            RecursiveReasoningCore(
                _config(mode="option_critic").model_copy(
                    update=conflicting_update
                )
            )

    with pytest.raises(ValueError, match="policy_loss_weight"):
        RecursiveReasoningCore(
            _config().model_copy(
                update={
                    "routed_loop_controller_policy_loss_weight": -0.1,
                }
            )
        )

    with pytest.raises(ValueError, match="sampled categorical"):
        RecursiveReasoningCore(
            _config(mode="option_critic").model_copy(
                update={
                    "routed_loop_controller_policy_loss_weight": 0.1,
                }
            )
        )

    with pytest.raises(ValueError, match="requires an active controller"):
        RecursiveReasoningCore(
            _config().model_copy(
                update={"routed_loop_controller_forced_route": 0}
            )
        )
    with pytest.raises(ValueError, match="outside the option bank"):
        RecursiveReasoningCore(
            _config(mode="option_critic").model_copy(
                update={"routed_loop_controller_forced_route": 3}
            )
        )
    with pytest.raises(ValueError, match="cannot train"):
        RecursiveReasoningCore(
            _config(mode="option_critic").model_copy(
                update={
                    "routed_loop_controller_forced_route": 0,
                    "routed_loop_controller_policy_loss_weight": 0.1,
                    "routed_loop_controller_stochastic_policy": True,
                }
            )
        )


def test_controller_uses_resolved_core_prefix_length() -> None:
    config = _config(mode="branching", batch_size=2).model_copy(
        update={
            "puzzle_emb_len": 0,
            "puzzle_emb_ndim": 48,
            "support_context": False,
            "num_puzzle_identifiers": 3,
        }
    )

    core = RecursiveReasoningCore(config)

    assert core.puzzle_emb_len == 2
    assert core.routed_loop_controller.prefix_tokens == 2


def test_configured_forced_route_reaches_every_controller_site() -> None:
    config = _config(mode="option_critic").model_copy(
        update={"routed_loop_controller_forced_route": 2}
    )
    model = _loss_model(config)
    model.train()
    batch = _batch()

    _, _, metrics, _, _ = model(
        carry=model.initial_carry(batch),
        batch=batch,
        return_keys=(),
    )

    torch.testing.assert_close(
        metrics["routed_loop_controller_option_2_load"],
        torch.tensor(4.0),
    )
    for option_index in (0, 1):
        torch.testing.assert_close(
            metrics[f"routed_loop_controller_option_{option_index}_load"],
            torch.tensor(0.0),
        )


def test_clock_film_dense_conversion_preserves_exact_logits() -> None:
    dense = _loss_model(_config())
    film_config = _config(mode="option_critic").model_copy(
        update={"routed_loop_controller_clock_film": True}
    )
    film = _loss_model(film_config)
    upgraded = _upgrade_dense_checkpoint_to_routed_loop_controller(
        dense.state_dict(),
        film,
    )
    film.load_state_dict(upgraded, strict=True)
    batch = _batch()
    dense.eval()
    film.eval()

    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, film_outputs, _ = film(
            carry=film.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and film_outputs is not None
    torch.testing.assert_close(
        film_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )


def test_plain_option_checkpoint_upgrades_to_zero_clock_film() -> None:
    plain = _loss_model(_config(mode="option_critic"))
    film = _loss_model(
        _config(mode="option_critic").model_copy(
            update={"routed_loop_controller_clock_film": True}
        )
    )
    plain_state = plain.state_dict()

    upgraded = _upgrade_dense_checkpoint_to_routed_loop_controller(
        plain_state,
        film,
    )
    film.load_state_dict(upgraded, strict=True)

    for key, value in plain_state.items():
        torch.testing.assert_close(upgraded[key], value, rtol=0, atol=0)
    added = set(upgraded) - set(plain_state)
    assert added
    assert all(".clock_film." in key for key in added)

    batch = _batch()
    plain.eval()
    film.eval()
    with torch.no_grad():
        _, _, _, plain_outputs, _ = plain(
            carry=plain.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, film_outputs, _ = film(
            carry=film.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
    assert plain_outputs is not None and film_outputs is not None
    torch.testing.assert_close(
        film_outputs["logits"],
        plain_outputs["logits"],
        rtol=0,
        atol=0,
    )


def test_policy_uniform_generation_is_stateless_and_step_keyed() -> None:
    arch = _config(mode="branching").model_copy(
        update={"routed_loop_controller_stochastic_policy": True}
    )
    config = SimpleNamespace(seed=23, arch=arch)
    batch = {"inputs": torch.zeros(3, 16, dtype=torch.long)}
    state = SimpleNamespace(step=17)
    before = torch.random.get_rng_state().clone()

    _attach_routed_loop_policy_uniforms(
        config,
        state,
        batch,
        rank=0,
    )
    first = batch["routed_loop_controller_uniforms"].clone()
    after = torch.random.get_rng_state().clone()
    del batch["routed_loop_controller_uniforms"]
    _attach_routed_loop_policy_uniforms(
        config,
        state,
        batch,
        rank=0,
    )
    second = batch["routed_loop_controller_uniforms"].clone()

    assert torch.equal(before, after)
    assert torch.equal(first, second)
    assert first.shape == (
        3,
        arch.H_cycles * (arch.L_cycles + 1),
        arch.routed_loop_controller_microsteps,
        2,
    )
    state.step += 1
    _attach_routed_loop_policy_uniforms(
        config,
        state,
        batch,
        rank=0,
    )
    assert not torch.equal(
        first,
        batch["routed_loop_controller_uniforms"],
    )


def test_persistent_act_refreshes_controller_uniforms_each_step() -> None:
    carry = SimpleNamespace(
        is_halted=torch.tensor((False, True)),
        active_batch={
            "inputs": torch.tensor(((1,), (2,))),
            "routed_loop_controller_uniforms": torch.zeros(2, 2, 1, 2),
        },
    )
    new_batch = {
        "inputs": torch.tensor(((3,), (4,))),
        "routed_loop_controller_uniforms": torch.ones(2, 2, 1, 2),
    }

    merged = RecursiveReasoningModel._merge_active_batch(
        None,
        carry,
        new_batch,
    )

    torch.testing.assert_close(
        merged["inputs"],
        torch.tensor(((1,), (4,))),
    )
    torch.testing.assert_close(
        merged["routed_loop_controller_uniforms"],
        torch.ones(2, 2, 1, 2),
    )


def test_group_relative_returns_use_batch_fallback_for_singletons() -> None:
    rewards = torch.tensor((1.0, 3.0, 10.0, 10.0, 5.0))
    identifiers = torch.tensor((0, 0, 1, 1, 2))

    returns = routed_loop_group_relative_returns(rewards, identifiers)
    batch_returns = routed_loop_group_relative_returns(rewards, None)

    torch.testing.assert_close(
        returns[:2],
        torch.tensor((-1.0, 1.0)),
    )
    torch.testing.assert_close(returns[2:4], torch.zeros(2))
    torch.testing.assert_close(returns[4], batch_returns[4])
    torch.testing.assert_close(
        routed_loop_group_relative_returns(
            rewards,
            torch.arange(rewards.numel()),
        ),
        batch_returns,
    )


def test_controller_rl_losses_ignore_fully_padded_examples() -> None:
    policy_terms = torch.tensor(
        ((0.5, -0.5), (1.0, -1.0), (100.0, -100.0)),
        requires_grad=True,
    )
    value_terms = torch.zeros(3, 2, requires_grad=True)
    entropy_terms = torch.tensor(
        ((0.2, 0.3), (0.4, 0.5), (100.0, 100.0)),
        requires_grad=True,
    )
    active_batch = {
        "labels": torch.tensor(((1,), (2,), (-100,))),
        "puzzle_identifiers": torch.tensor((0, 0, 1)),
    }

    loss, metrics = routed_loop_controller_auxiliary(
        _controller_rl_outputs(
            policy_terms,
            value_terms,
            entropy_terms,
        ),
        active_batch,
        torch.tensor((1.0, 3.0, 1_000.0)),
        _controller_rl_config(),
    )
    assert isinstance(loss, torch.Tensor)
    loss.backward()

    assert torch.count_nonzero(policy_terms.grad[:2]) > 0
    assert torch.count_nonzero(value_terms.grad[:2]) > 0
    assert torch.count_nonzero(entropy_terms.grad[:2]) > 0
    torch.testing.assert_close(
        policy_terms.grad[2],
        torch.zeros(2),
    )
    torch.testing.assert_close(
        value_terms.grad[2],
        torch.zeros(2),
    )
    torch.testing.assert_close(
        entropy_terms.grad[2],
        torch.zeros(2),
    )
    torch.testing.assert_close(
        metrics["routed_loop_controller_policy_entropy"],
        entropy_terms[:2].detach().sum(),
    )


def test_controller_actor_masks_singletons_but_critic_calibrates_them() -> None:
    policy_terms = torch.ones(3, 2, requires_grad=True)
    value_terms = torch.zeros(3, 2, requires_grad=True)
    entropy_terms = torch.ones(3, 2, requires_grad=True)
    active_batch = {
        "labels": torch.tensor(((1,), (2,), (3,))),
        "puzzle_identifiers": torch.tensor((0, 0, 1)),
    }

    loss, metrics = routed_loop_controller_auxiliary(
        _controller_rl_outputs(
            policy_terms,
            value_terms,
            entropy_terms,
        ),
        active_batch,
        torch.tensor((1.0, 3.0, 7.0)),
        _controller_rl_config(),
    )
    assert isinstance(loss, torch.Tensor)
    loss.backward()

    torch.testing.assert_close(
        metrics["routed_loop_controller_actor_examples"],
        torch.tensor(2.0),
    )
    torch.testing.assert_close(
        policy_terms.grad[2],
        torch.zeros(2),
    )
    assert torch.count_nonzero(value_terms.grad[2]) > 0
    assert torch.count_nonzero(entropy_terms.grad[2]) > 0


@pytest.mark.parametrize("mode", CONTROLLER_MODES)
def test_dense_checkpoint_conversion_preserves_exact_logits(mode: str) -> None:
    dense = _loss_model(_config())
    controller = _loss_model(_config(mode=mode))
    dense_state = dense.state_dict()

    upgraded = _upgrade_dense_checkpoint_to_routed_loop_controller(
        dense_state,
        controller,
    )
    controller.load_state_dict(upgraded, strict=True)
    controller_keys = [
        key for key in controller.state_dict()
        if "routed_loop_controller." in key
    ]
    assert controller_keys
    assert all(key in upgraded for key in controller_keys)
    for key, value in dense_state.items():
        torch.testing.assert_close(upgraded[key], value, rtol=0, atol=0)

    dense.eval()
    controller.eval()
    batch = _batch()
    dense_carry = dense.initial_carry(batch)
    controller_carry = controller.initial_carry(batch)
    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense_carry,
            batch=batch,
            return_keys=("logits",),
        )
        _, _, controller_metrics, controller_outputs, _ = controller(
            carry=controller_carry,
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and controller_outputs is not None
    torch.testing.assert_close(
        controller_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )
    assert "routed_loop_controller_option_0_load" in controller_metrics
    assert "routed_loop_controller_policy_loss" not in controller_metrics


def test_active_token_dense_conversion_preserves_exact_logits() -> None:
    dense = _loss_model(_config())
    active_config = _config(mode="option_critic").model_copy(
        update={
            "routed_loop_controller_active_tokens": 4,
            "routed_loop_controller_active_token_rank": 8,
        }
    )
    active_model = _loss_model(active_config)
    upgraded = _upgrade_dense_checkpoint_to_routed_loop_controller(
        dense.state_dict(),
        active_model,
    )
    active_model.load_state_dict(upgraded, strict=True)

    dense.eval()
    active_model.eval()
    batch = _batch()
    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, metrics, active_outputs, _ = active_model(
            carry=active_model.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and active_outputs is not None
    torch.testing.assert_close(
        active_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )
    assert "routed_loop_controller_active_token_opcode_entropy" in metrics
    assert "routed_loop_controller_active_token_write_rate" in metrics


@pytest.mark.parametrize("mode", CONTROLLER_MODES)
def test_controller_full_backward_and_metrics(mode: str) -> None:
    config = _config(mode=mode).model_copy(
        update={
            "routed_loop_controller_policy_loss_weight": 0.1,
            "routed_loop_controller_value_loss_weight": 0.1,
            "routed_loop_controller_entropy_loss_weight": 0.01,
            "routed_loop_controller_stochastic_policy": True,
        }
    )
    model = _loss_model(config)
    model.train()
    batch = _batch()
    batch["routed_loop_controller_uniforms"] = torch.rand(
        (
            4,
            config.H_cycles * (config.L_cycles + 1),
            config.routed_loop_controller_microsteps,
            2,
        ),
        generator=torch.Generator().manual_seed(911),
    )
    carry = model.initial_carry(batch)
    return_keys = (
        "routed_loop_controller_policy_log_prob",
        "routed_loop_controller_value",
        "routed_loop_controller_policy_entropy",
        "routed_loop_controller_policy_terms",
        "routed_loop_controller_value_terms",
        "routed_loop_controller_policy_entropy_terms",
        "routed_loop_controller_calls",
    )

    _, loss, metrics, outputs, _ = model(
        carry=carry,
        batch=batch,
        return_keys=return_keys,
    )
    loss.backward()

    assert outputs is not None
    assert torch.isfinite(loss)
    assert outputs["routed_loop_controller_policy_log_prob"].shape == (4,)
    assert outputs["routed_loop_controller_value"].shape == (4,)
    assert outputs["routed_loop_controller_policy_entropy"].shape == (4,)
    assert outputs["routed_loop_controller_calls"].item() == 4
    # Only the final gradient window contributes optimization terms; earlier
    # recurrent calls are warm-up diagnostics under no_grad.
    decision_count = (
        (config.L_cycles + 1)
        * config.routed_loop_controller_microsteps
    )
    for name in (
        "routed_loop_controller_policy_terms",
        "routed_loop_controller_value_terms",
        "routed_loop_controller_policy_entropy_terms",
    ):
        assert outputs[name].shape == (4, decision_count)
    for metric_name in (
        "routed_loop_controller_aux_loss",
        "routed_loop_controller_policy_loss",
        "routed_loop_controller_value_loss",
        "routed_loop_controller_entropy_loss",
        "routed_loop_controller_mean_depth",
        "routed_loop_controller_calls",
    ):
        assert metric_name in metrics
        assert torch.isfinite(metrics[metric_name])
    option_load = torch.stack(
        [
            metrics[f"routed_loop_controller_option_{index}_load"]
            for index in range(3)
        ]
    )
    torch.testing.assert_close(option_load.sum(), torch.tensor(4.0))

    controller = model.model.core.routed_loop_controller
    for operator in controller.operator_bank.operators:
        assert operator.up.weight.grad is not None
        assert torch.isfinite(operator.up.weight.grad).all()
    assert controller.policy[-1].weight.grad is not None
    assert controller.value[-1].weight.grad is not None
    assert torch.count_nonzero(controller.value[-1].weight.grad) > 0
    if mode == "branching":
        assert controller.branch_compare[-1].weight.grad is not None
        assert torch.count_nonzero(
            controller.branch_compare[-1].weight.grad
        ) > 0
    if mode in {"option_critic", "adaptive_depth"}:
        assert controller.depth_policy[-1].weight.grad is not None


def test_controller_metrics_weight_only_valid_padded_examples() -> None:
    model = _loss_model(_config(mode="option_critic"))
    model.train()
    batch = _batch()
    batch["labels"][-1].fill_(-100)

    _, _, metrics, _, _ = model(
        carry=model.initial_carry(batch),
        batch=batch,
        return_keys=(),
    )

    option_load = torch.stack(
        [
            metrics[f"routed_loop_controller_option_{index}_load"]
            for index in range(3)
        ]
    )
    torch.testing.assert_close(option_load.sum(), torch.tensor(3.0))


def test_controller_rl_masks_padded_examples_from_actor_and_critic() -> None:
    config = _config(mode="branching").model_copy(
        update={
            "routed_loop_controller_policy_loss_weight": 0.1,
            "routed_loop_controller_value_loss_weight": 0.1,
            "routed_loop_controller_entropy_loss_weight": 0.01,
            "routed_loop_controller_stochastic_policy": True,
        }
    )
    model = _loss_model(config)
    model.train()
    batch = _batch()
    batch["labels"][-1].fill_(-100)
    batch["routed_loop_controller_uniforms"] = torch.rand(
        4,
        config.H_cycles * (config.L_cycles + 1),
        config.routed_loop_controller_microsteps,
        2,
        generator=torch.Generator().manual_seed(612),
    )

    _, loss, metrics, _, _ = model(
        carry=model.initial_carry(batch),
        batch=batch,
        return_keys=(),
    )
    loss.backward()

    # IDs are [0, 0, 1, 1], but the final member of group 1 is padding.
    # Only the two valid members of group 0 can receive actor credit.
    torch.testing.assert_close(
        metrics["routed_loop_controller_actor_examples"],
        torch.tensor(2.0),
    )
    assert torch.isfinite(
        metrics["routed_loop_controller_value_loss"]
    )


@pytest.mark.parametrize("mode", CONTROLLER_MODES)
def test_controller_checkpoint_strict_save_reload(
    mode: str,
    tmp_path,
) -> None:
    source = _loss_model(_config(mode=mode))
    checkpoint_path = tmp_path / f"{mode}.pt"
    torch.save(source.state_dict(), checkpoint_path)
    saved_state = torch.load(checkpoint_path, weights_only=True)
    target = _loss_model(_config(mode=mode))

    converted = _upgrade_dense_checkpoint_to_routed_loop_controller(
        saved_state,
        target,
    )
    assert converted is saved_state
    target.load_state_dict(converted, strict=True)

    for key, value in source.state_dict().items():
        torch.testing.assert_close(
            target.state_dict()[key],
            value,
            rtol=0,
            atol=0,
        )
