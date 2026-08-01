from __future__ import annotations

from types import SimpleNamespace

from models.losses import ACTLossHeadV2, loop_residual_auxiliary
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    RecursiveReasoningCore,
    RecursiveReasoningModel,
)
from pretrain import _upgrade_checkpoint_to_loop_residuals
import pytest
import torch


def _config(
    *,
    batch_size: int = 4,
    **updates,
) -> RecursiveReasoningConfig:
    config = RecursiveReasoningConfig(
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
    )
    return config.model_copy(update=updates)


def _clock_updates() -> dict:
    return {
        "routed_loop_controller_mode": "option_critic",
        "routed_loop_controller_num_options": 3,
        "routed_loop_controller_rank": 8,
        "routed_loop_controller_microsteps": 2,
        "routed_loop_controller_option_dwell": 1,
        "routed_loop_controller_clock_film": True,
    }


def _attention_updates() -> dict:
    return {
        "loop_attention_residual": True,
        "loop_attention_key_dim": 8,
        "loop_attention_conditioned": True,
        "loop_attention_history_scope": "full",
        "loop_attention_max_history": 0,
    }


def _predictive_updates() -> dict:
    return {
        "predictive_coding_residual": True,
        "predictive_coding_rank": 8,
        "predictive_coding_aux_weight": 0.01,
        "predictive_coding_error_context": True,
    }


def _batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(123)
    return {
        "inputs": torch.randint(
            0,
            12,
            (batch_size, 16),
            generator=generator,
        ),
        "labels": torch.randint(
            0,
            12,
            (batch_size, 16),
            generator=generator,
        ),
        "puzzle_identifiers": (
            torch.arange(batch_size, dtype=torch.long) // 2
        ),
        "support_inputs": torch.randint(
            0,
            12,
            (batch_size, 2, 16),
            generator=generator,
        ),
        "support_labels": torch.randint(
            0,
            12,
            (batch_size, 2, 16),
            generator=generator,
        ),
        "support_mask": torch.ones(
            batch_size,
            2,
            dtype=torch.bool,
        ),
    }


def _loss_model(config: RecursiveReasoningConfig) -> ACTLossHeadV2:
    return ACTLossHeadV2(
        RecursiveReasoningModel(config.model_dump()),
        loss_type="stablemax_cross_entropy",
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    (
        ({"loop_attention_key_dim": -1}, "nonnegative"),
        ({"loop_attention_key_dim": 33}, "cannot exceed"),
        ({"loop_attention_history_scope": "bad"}, "history_scope"),
        ({"loop_attention_max_history": -1}, "nonnegative"),
        (
            {"loop_attention_conditioned": True},
            "requires loop attention",
        ),
        ({"predictive_coding_rank": 0}, "must be positive"),
        ({"predictive_coding_aux_weight": -0.1}, "nonnegative"),
        (
            {"predictive_coding_error_context": True},
            "requires predictive coding",
        ),
    ),
)
def test_loop_residual_config_validation(
    updates: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        RecursiveReasoningCore(_config(**updates))


def test_core_uses_shared_trainable_query_slots() -> None:
    config = _config(**_attention_updates())
    core = RecursiveReasoningCore(config)
    attention = core.loop_attention_residual

    assert attention.total_loop_calls == (
        config.H_cycles * (config.L_cycles + 1)
    )
    assert attention.query_slots == config.L_cycles + 1
    assert len(attention.queries) == config.L_cycles + 1
    assert len(attention.gates) == config.L_cycles + 1
    assert attention.prefix_tokens == core.puzzle_emb_len


@pytest.mark.parametrize(
    "residual_updates",
    (
        _attention_updates(),
        _predictive_updates(),
        _attention_updates() | _predictive_updates(),
    ),
)
def test_optional_modules_do_not_shift_global_rng(
    residual_updates: dict,
) -> None:
    seed = 867_5309
    torch.manual_seed(seed)
    RecursiveReasoningCore(_config(**_clock_updates()))
    source_rng_state = torch.random.get_rng_state()

    torch.manual_seed(seed)
    RecursiveReasoningCore(
        _config(**(_clock_updates() | residual_updates))
    )
    residual_rng_state = torch.random.get_rng_state()

    torch.testing.assert_close(
        residual_rng_state,
        source_rng_state,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "target_updates",
    (
        _attention_updates(),
        _predictive_updates(),
        _attention_updates() | _predictive_updates(),
    ),
)
def test_dense_checkpoint_conversion_preserves_exact_logits(
    target_updates: dict,
) -> None:
    dense = _loss_model(_config())
    residual = _loss_model(_config(**target_updates))
    dense_state = dense.state_dict()

    upgraded = _upgrade_checkpoint_to_loop_residuals(
        dense_state,
        residual,
    )
    residual.load_state_dict(upgraded, strict=True)

    assert upgraded is not dense_state
    for key, value in dense_state.items():
        torch.testing.assert_close(
            upgraded[key],
            value,
            rtol=0,
            atol=0,
        )
    added = set(upgraded) - set(dense_state)
    assert added
    expected_markers = {
        marker
        for enabled, marker in (
            (
                target_updates.get("loop_attention_residual", False),
                "loop_attention_residual.",
            ),
            (
                target_updates.get("predictive_coding_residual", False),
                "predictive_coding_residual.",
            ),
        )
        if enabled
    }
    assert all(
        any(marker in key for marker in expected_markers)
        for key in added
    )

    batch = _batch()
    dense.eval()
    residual.eval()
    with torch.no_grad():
        _, _, _, dense_outputs, _ = dense(
            carry=dense.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, residual_outputs, _ = residual(
            carry=residual.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert dense_outputs is not None and residual_outputs is not None
    torch.testing.assert_close(
        residual_outputs["logits"],
        dense_outputs["logits"],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "residual_updates",
    (
        _attention_updates(),
        _predictive_updates(),
    ),
)
def test_clockfilm_checkpoint_conversion_preserves_exact_logits(
    residual_updates: dict,
) -> None:
    clock_config = _config(**_clock_updates())
    source = _loss_model(clock_config)
    target = _loss_model(
        _config(**(_clock_updates() | residual_updates))
    )

    upgraded = _upgrade_checkpoint_to_loop_residuals(
        source.state_dict(),
        target,
    )
    target.load_state_dict(upgraded, strict=True)
    batch = _batch()
    source.eval()
    target.eval()

    with torch.no_grad():
        _, _, _, source_outputs, _ = source(
            carry=source.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )
        _, _, _, target_outputs, _ = target(
            carry=target.initial_carry(batch),
            batch=batch,
            return_keys=("logits",),
        )

    assert source_outputs is not None and target_outputs is not None
    torch.testing.assert_close(
        target_outputs["logits"],
        source_outputs["logits"],
        rtol=0,
        atol=0,
    )


def test_checkpoint_upgrader_refuses_to_fill_partial_family() -> None:
    source = _loss_model(_config())
    target = _loss_model(_config(**_attention_updates()))
    target_state = target.state_dict()
    attention_keys = sorted(
        key
        for key in target_state
        if "loop_attention_residual." in key
    )
    assert len(attention_keys) > 1
    partial_state = dict(source.state_dict())
    partial_state[attention_keys[0]] = target_state[
        attention_keys[0]
    ].clone()

    converted = _upgrade_checkpoint_to_loop_residuals(
        partial_state,
        target,
    )

    assert converted is partial_state
    with pytest.raises(RuntimeError, match="Missing key"):
        target.load_state_dict(converted, strict=True)


def test_complete_residual_checkpoint_is_not_reinitialized() -> None:
    source = _loss_model(
        _config(
            **(_attention_updates() | _predictive_updates())
        )
    )
    target = _loss_model(
        _config(
            **(_attention_updates() | _predictive_updates())
        )
    )
    state = source.state_dict()

    converted = _upgrade_checkpoint_to_loop_residuals(state, target)

    assert converted is state
    target.load_state_dict(converted, strict=True)
    for key, value in state.items():
        torch.testing.assert_close(
            target.state_dict()[key],
            value,
            rtol=0,
            atol=0,
        )


def test_attention_forward_reports_all_calls_and_trains_shared_gates() -> None:
    config = _config(**_attention_updates())
    model = _loss_model(config)
    model.train()
    batch = _batch()
    return_keys = (
        "loop_attention_calls",
        "loop_attention_source_load",
        "loop_attention_entropy",
        "loop_attention_gate",
        "loop_attention_correction_rms",
    )

    _, loss, metrics, outputs, _ = model(
        carry=model.initial_carry(batch),
        batch=batch,
        return_keys=return_keys,
    )
    loss.backward()

    assert outputs is not None
    call_count = config.H_cycles * (config.L_cycles + 1)
    torch.testing.assert_close(
        outputs["loop_attention_calls"],
        torch.tensor(float(call_count)),
    )
    assert outputs["loop_attention_source_load"].shape == (
        call_count,
        call_count + 1,
    )
    torch.testing.assert_close(
        outputs["loop_attention_source_load"].sum(dim=-1),
        torch.ones(call_count),
    )
    torch.testing.assert_close(
        outputs["loop_attention_gate"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        outputs["loop_attention_correction_rms"],
        torch.tensor(0.0),
    )
    for name in (
        "entropy",
        "gate",
        "correction_rms",
        "calls",
    ):
        assert f"loop_attention_{name}" in metrics
        assert torch.isfinite(metrics[f"loop_attention_{name}"])
    torch.testing.assert_close(
        metrics["loop_attention_calls"],
        torch.tensor(float(batch["labels"].shape[0] * call_count)),
    )

    attention = model.model.core.loop_attention_residual
    for gate in attention.gates:
        assert gate.grad is not None
        assert torch.count_nonzero(gate.grad) > 0
    assert attention.condition_up.weight.grad is not None
    assert torch.count_nonzero(attention.condition_up.weight.grad) > 0


def test_predictive_forward_uses_only_final_window_nll_for_optimization() -> None:
    config = _config(
        **(_clock_updates() | _predictive_updates())
    )
    model = _loss_model(config)
    model.train()
    batch = _batch()
    return_keys = (
        "predictive_coding_calls",
        "predictive_coding_nll_per_example",
        "predictive_coding_nll",
        "predictive_coding_error_rms",
        "predictive_coding_correction_rms",
        "predictive_coding_error_context_rms",
    )

    _, loss, metrics, outputs, _ = model(
        carry=model.initial_carry(batch),
        batch=batch,
        return_keys=return_keys,
    )
    loss.backward()

    assert outputs is not None
    call_count = config.H_cycles * (config.L_cycles + 1)
    torch.testing.assert_close(
        outputs["predictive_coding_calls"],
        torch.tensor(float(call_count)),
    )
    # NLL terms from no-grad warmup calls are diagnostics only.  The core
    # exposes one final-window mean per example to the loss head.
    assert outputs["predictive_coding_nll_per_example"].shape == (
        batch["labels"].shape[0],
    )
    assert torch.isfinite(
        outputs["predictive_coding_nll_per_example"]
    ).all()
    assert metrics["predictive_coding_aux_loss"] > 0
    for name in (
        "nll",
        "error_rms",
        "correction_rms",
        "error_context_rms",
        "calls",
    ):
        assert f"predictive_coding_{name}" in metrics
        assert torch.isfinite(metrics[f"predictive_coding_{name}"])

    predictive = model.model.core.predictive_coding_residual
    for parameter in (
        predictive.predictor_up.weight,
        predictive.precision_weight,
        predictive.corrector_up.weight,
    ):
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) > 0


def test_loop_residual_auxiliary_masks_padded_examples() -> None:
    batch_size = 3
    labels = torch.zeros(batch_size, 16, dtype=torch.long)
    labels[-1].fill_(-100)
    outputs = {
        "predictive_coding_nll_per_example": torch.tensor(
            (1.0, 2.0, 100.0),
            requires_grad=True,
        )
    }
    for prefix, names in (
        (
            "loop_attention",
            (
                "entropy",
                "effective_sources",
                "max_weight",
                "anchor_weight",
                "current_weight",
                "off_diagonal_weight",
                "effective_age",
                "gate",
                "gate_abs",
                "query_norm",
                "retrieval_rms_ratio",
                "correction_rms",
                "calls",
            ),
        ),
        (
            "predictive_coding",
            (
                "nll",
                "error_rms",
                "precision_mean",
                "precision_std",
                "precision_min",
                "precision_max",
                "correction_rms",
                "error_context_rms",
                "calls",
            ),
        ),
    ):
        outputs.update(
            {
                f"{prefix}_{name}": torch.tensor(1.0)
                for name in names
            }
        )

    loss, metrics = loop_residual_auxiliary(
        outputs,
        {"labels": labels},
        SimpleNamespace(predictive_coding_aux_weight=0.1),
    )

    torch.testing.assert_close(loss, torch.tensor(0.3))
    torch.testing.assert_close(
        metrics["loop_attention_calls"],
        torch.tensor(2.0),
    )
    torch.testing.assert_close(
        metrics["predictive_coding_calls"],
        torch.tensor(2.0),
    )
    loss.backward()
    torch.testing.assert_close(
        outputs["predictive_coding_nll_per_example"].grad,
        torch.tensor((0.1, 0.1, 0.0)),
    )


def test_loop_residual_auxiliary_rejects_bad_nll_shape() -> None:
    outputs = {
        "predictive_coding_calls": torch.tensor(1.0),
        "predictive_coding_nll_per_example": torch.ones(2, 1),
    }
    for name in (
        "nll",
        "error_rms",
        "precision_mean",
        "precision_std",
        "precision_min",
        "precision_max",
        "correction_rms",
        "error_context_rms",
    ):
        outputs[f"predictive_coding_{name}"] = torch.tensor(1.0)

    with pytest.raises(ValueError, match=r"shape \[batch\]"):
        loop_residual_auxiliary(
            outputs,
            {"labels": torch.zeros(2, 16, dtype=torch.long)},
            SimpleNamespace(predictive_coding_aux_weight=0.1),
        )
