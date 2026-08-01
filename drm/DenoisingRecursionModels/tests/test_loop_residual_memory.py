from __future__ import annotations

from dataclasses import replace
import math

from drm_optimizers import split_muon_parameters
from models.loop_residual_memory import (
    LoopAttentionResidual,
    LoopAttentionSource,
    LoopResidualContext,
    PredictiveCodingResidual,
    loop_clock,
)
import pytest
import torch


HIDDEN_SIZE = 8
GRID_TOKENS = 16
PREFIX_TOKENS = 2
TOTAL_TOKENS = PREFIX_TOKENS + GRID_TOKENS
TOTAL_LOOP_CALLS = 5


def _context(
    *,
    batch_size: int = 3,
    loop_call: int = 2,
    mode: int = 0,
) -> LoopResidualContext:
    return LoopResidualContext(
        task_vector=torch.linspace(
            -0.7,
            0.9,
            batch_size * HIDDEN_SIZE,
        ).reshape(batch_size, HIDDEN_SIZE),
        outer_timestep=torch.linspace(0.1, 0.9, batch_size),
        mask_fraction=torch.linspace(0.8, 0.2, batch_size),
        inner_step=1,
        inner_steps=2,
        mode=mode,
        loop_call=loop_call,
        total_loop_calls=TOTAL_LOOP_CALLS,
    )


def _states(
    *,
    batch_size: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(123)
    hidden_states = torch.randn(
        batch_size,
        TOTAL_TOKENS,
        HIDDEN_SIZE,
        generator=generator,
    )
    current_states = hidden_states + torch.randn(
        hidden_states.shape,
        generator=generator,
    )
    anchor = torch.randn(
        hidden_states.shape,
        generator=generator,
    )
    return hidden_states, current_states, anchor


def _attention(
    **updates,
) -> LoopAttentionResidual:
    arguments = {
        "hidden_size": HIDDEN_SIZE,
        "prefix_tokens": PREFIX_TOKENS,
        "total_loop_calls": TOTAL_LOOP_CALLS,
        "key_dim": 4,
        "conditioned": True,
        "history_scope": "full",
        "max_history": 0,
    }
    arguments.update(updates)
    torch.manual_seed(17)
    return LoopAttentionResidual(**arguments)


def _predictive(
    **updates,
) -> PredictiveCodingResidual:
    arguments = {
        "hidden_size": HIDDEN_SIZE,
        "grid_tokens": GRID_TOKENS,
        "prefix_tokens": PREFIX_TOKENS,
        "rank": 4,
        "error_context": True,
    }
    arguments.update(updates)
    torch.manual_seed(19)
    return PredictiveCodingResidual(**arguments)


def test_loop_clock_is_bounded_and_tracks_the_loop_call() -> None:
    context = _context(batch_size=2, loop_call=0)
    first = loop_clock(context, dtype=torch.float32)
    last = loop_clock(
        replace(context, loop_call=TOTAL_LOOP_CALLS - 1),
        dtype=torch.float32,
    )

    assert first.shape == (2, 9)
    assert torch.isfinite(first).all()
    assert torch.isfinite(last).all()
    torch.testing.assert_close(first[:, 4], torch.zeros(2))
    torch.testing.assert_close(last[:, 4], torch.ones(2))
    torch.testing.assert_close(last[:, 6], torch.ones(2))
    torch.testing.assert_close(
        last[:, 7],
        torch.zeros(2),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(last[:, 8], -torch.ones(2))


@pytest.mark.parametrize("conditioned", (False, True))
@pytest.mark.parametrize("key_dim", (0, 4))
def test_attention_residual_is_exact_identity_at_initialization(
    conditioned: bool,
    key_dim: int,
) -> None:
    module = _attention(conditioned=conditioned, key_dim=key_dim)
    hidden_states, current_states, anchor = _states()
    history = [
        LoopAttentionSource(
            value=torch.randn_like(
                current_states[:, PREFIX_TOKENS:],
            ),
            loop_call=0,
            mode=0,
        ),
        LoopAttentionSource(
            value=torch.randn_like(
                current_states[:, PREFIX_TOKENS:],
            ),
            loop_call=1,
            mode=1,
        ),
    ]

    output, source, diagnostics = module(
        hidden_states,
        current_states,
        anchor=anchor,
        history=history,
        context=_context(),
    )

    assert torch.equal(output, current_states)
    assert torch.equal(
        output[:, :PREFIX_TOKENS],
        current_states[:, :PREFIX_TOKENS],
    )
    assert torch.equal(
        source.value,
        current_states[:, PREFIX_TOKENS:]
        - hidden_states[:, PREFIX_TOKENS:],
    )
    assert source.loop_call == 2
    assert source.mode == 0
    torch.testing.assert_close(
        diagnostics["source_load"].sum(),
        torch.tensor(1.0),
    )
    torch.testing.assert_close(
        diagnostics["gate_abs"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        diagnostics["correction_rms"],
        torch.tensor(0.0),
    )
    for value in diagnostics.values():
        assert torch.isfinite(value).all()


def test_attention_residual_filters_mode_and_caps_history() -> None:
    module = _attention(
        conditioned=False,
        history_scope="mode",
        max_history=2,
    )
    hidden_states, current_states, anchor = _states(batch_size=1)
    history = [
        LoopAttentionSource(
            value=torch.full(
                (1, GRID_TOKENS, HIDDEN_SIZE),
                float(loop_call + 1),
            ),
            loop_call=loop_call,
            mode=mode,
        )
        for loop_call, mode in ((0, 0), (1, 1), (2, 0), (3, 0))
    ]

    _, _, diagnostics = module(
        hidden_states,
        current_states,
        anchor=anchor,
        history=history,
        context=_context(batch_size=1, loop_call=4, mode=0),
    )

    # Anchor, calls 2 and 3, and the current call are all equally weighted
    # because every query starts at zero.  Calls 0 and 1 were filtered/capped.
    expected = torch.tensor((0.25, 0.0, 0.0, 0.25, 0.25, 0.25))
    torch.testing.assert_close(
        diagnostics["source_load"],
        expected,
    )
    torch.testing.assert_close(
        diagnostics["effective_sources"],
        torch.tensor(4.0),
    )
    torch.testing.assert_close(
        diagnostics["off_diagonal_weight"],
        torch.tensor(0.5),
    )


def test_attention_residual_changes_only_cells_after_gate_opens() -> None:
    module = _attention(conditioned=False)
    hidden_states, current_states, anchor = _states()
    context = _context()
    with torch.no_grad():
        module.gates[context.loop_call].fill_(math.atanh(0.5))

    output, _, diagnostics = module(
        hidden_states,
        current_states,
        anchor=anchor,
        history=[],
        context=context,
    )

    assert torch.equal(
        output[:, :PREFIX_TOKENS],
        current_states[:, :PREFIX_TOKENS],
    )
    assert not torch.equal(
        output[:, PREFIX_TOKENS:],
        current_states[:, PREFIX_TOKENS:],
    )
    torch.testing.assert_close(
        diagnostics["gate"],
        torch.tensor(0.5),
    )
    assert diagnostics["correction_rms"] > 0


def test_attention_residual_gate_and_routing_receive_gradients() -> None:
    module = _attention(conditioned=True, key_dim=4)
    hidden_states, current_states, anchor = _states()
    context = _context()
    with torch.no_grad():
        module.gates[context.loop_call].fill_(0.3)
        module.queries[context.loop_call].fill_(0.2)

    output, _, _ = module(
        hidden_states,
        current_states,
        anchor=anchor,
        history=[
            LoopAttentionSource(
                value=torch.randn_like(
                    current_states[:, PREFIX_TOKENS:],
                ),
                loop_call=1,
                mode=0,
            )
        ],
        context=context,
    )
    output[:, PREFIX_TOKENS:].square().mean().backward()

    assert module.gates[context.loop_call].grad is not None
    assert torch.count_nonzero(module.gates[context.loop_call].grad) > 0
    assert module.queries[context.loop_call].grad is not None
    assert torch.count_nonzero(module.queries[context.loop_call].grad) > 0
    assert module.key_projection.weight.grad is not None
    assert torch.count_nonzero(module.key_projection.weight.grad) > 0
    assert module.condition_up.weight.grad is not None
    assert torch.count_nonzero(module.condition_up.weight.grad) > 0


def test_attention_query_slots_repeat_across_unrolled_cycles() -> None:
    module = _attention(
        conditioned=False,
        query_slots=2,
    )
    hidden_states, current_states, anchor = _states(batch_size=1)
    with torch.no_grad():
        module.gates[0].fill_(0.2)
        module.gates[1].fill_(-0.2)

    even, _, even_diagnostics = module(
        hidden_states,
        current_states,
        anchor=anchor,
        history=[],
        context=_context(batch_size=1, loop_call=4),
    )
    odd, _, odd_diagnostics = module(
        hidden_states,
        current_states,
        anchor=anchor,
        history=[],
        context=_context(batch_size=1, loop_call=3),
    )

    assert len(module.queries) == 2
    assert len(module.gates) == 2
    assert not torch.equal(even, odd)
    assert even_diagnostics["gate"] > 0
    assert odd_diagnostics["gate"] < 0


def test_loop_residual_optimizer_partition_keeps_queries_out_of_muon() -> None:
    attention = _attention(conditioned=True, key_dim=4)
    muon, auxiliary = split_muon_parameters(attention)
    names = {
        id(parameter): name
        for name, parameter in attention.named_parameters()
    }
    muon_names = {names[id(parameter)] for parameter in muon}
    auxiliary_names = {names[id(parameter)] for parameter in auxiliary}

    assert "key_projection.weight" in muon_names
    assert "condition_down.weight" in muon_names
    assert "condition_up.weight" in muon_names
    assert all(
        f"queries.{index}" in auxiliary_names
        for index in range(TOTAL_LOOP_CALLS)
    )
    assert all(
        f"gates.{index}" in auxiliary_names
        for index in range(TOTAL_LOOP_CALLS)
    )

    predictive = _predictive()
    muon, auxiliary = split_muon_parameters(predictive)
    names = {
        id(parameter): name
        for name, parameter in predictive.named_parameters()
    }
    muon_names = {names[id(parameter)] for parameter in muon}
    auxiliary_names = {names[id(parameter)] for parameter in auxiliary}
    assert {
        "predictor_down.weight",
        "predictor_up.weight",
        "corrector_down.weight",
        "spatial_kernel",
        "corrector_up.weight",
        "context_down.weight",
        "context_up.weight",
    } <= muon_names
    assert {
        "predictor_clock.bias",
        "precision_weight",
        "precision_bias",
        "corrector_clock.bias",
        "context_down.bias",
    } <= auxiliary_names


@pytest.mark.parametrize(
    ("updates", "match"),
    (
        ({"hidden_size": 0}, "positive"),
        ({"query_slots": 0}, "query_slots"),
        ({"prefix_tokens": -1}, "nonnegative"),
        ({"key_dim": HIDDEN_SIZE + 1}, "at most hidden_size"),
        ({"history_scope": "bad"}, "history_scope"),
        ({"max_history": -1}, "nonnegative"),
    ),
)
def test_attention_residual_rejects_invalid_configuration(
    updates: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _attention(**updates)


def test_predictive_coding_is_exact_identity_with_trainable_nll() -> None:
    module = _predictive()
    hidden_states, input_injection, _ = _states()

    corrected, error_context, diagnostics = module(
        hidden_states,
        input_injection,
        context=_context(),
    )

    assert torch.equal(corrected, hidden_states)
    assert torch.equal(
        corrected[:, :PREFIX_TOKENS],
        hidden_states[:, :PREFIX_TOKENS],
    )
    assert error_context is not None
    assert torch.count_nonzero(error_context) == 0
    assert diagnostics["nll_per_example"].shape == (hidden_states.shape[0],)
    assert diagnostics["nll_per_example"].requires_grad
    torch.testing.assert_close(
        diagnostics["precision_mean"],
        torch.tensor(1.0),
    )
    torch.testing.assert_close(
        diagnostics["precision_std"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        diagnostics["correction_rms"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        diagnostics["error_context_rms"],
        torch.tensor(0.0),
    )


def test_predictive_nll_trains_predictor_and_precision() -> None:
    module = _predictive()
    hidden_states, input_injection, _ = _states()
    _, _, diagnostics = module(
        hidden_states,
        input_injection,
        context=_context(),
    )

    diagnostics["nll_per_example"].sum().backward()

    assert module.predictor_up.weight.grad is not None
    assert torch.count_nonzero(module.predictor_up.weight.grad) > 0
    assert module.precision_weight.grad is not None
    assert torch.count_nonzero(module.precision_weight.grad) > 0
    assert module.precision_bias.grad is not None
    assert torch.count_nonzero(module.precision_bias.grad) > 0


def test_predictive_corrector_and_error_context_receive_gradients() -> None:
    module = _predictive()
    hidden_states, input_injection, _ = _states()
    corrected, error_context, _ = module(
        hidden_states,
        input_injection,
        context=_context(),
    )
    assert error_context is not None

    (
        corrected[:, PREFIX_TOKENS:].square().mean()
        + error_context.sum()
    ).backward()

    assert module.corrector_up.weight.grad is not None
    assert torch.count_nonzero(module.corrector_up.weight.grad) > 0
    assert module.context_up.weight.grad is not None
    assert torch.count_nonzero(module.context_up.weight.grad) > 0


def test_predictive_correction_never_changes_prefix_tokens() -> None:
    module = _predictive()
    hidden_states, input_injection, _ = _states()
    with torch.no_grad():
        module.corrector_up.weight.fill_(0.05)
        module.context_up.weight.fill_(0.05)

    corrected, error_context, diagnostics = module(
        hidden_states,
        input_injection,
        context=_context(),
    )

    assert torch.equal(
        corrected[:, :PREFIX_TOKENS],
        hidden_states[:, :PREFIX_TOKENS],
    )
    assert not torch.equal(
        corrected[:, PREFIX_TOKENS:],
        hidden_states[:, PREFIX_TOKENS:],
    )
    assert error_context is not None
    assert torch.count_nonzero(error_context) > 0
    assert diagnostics["correction_rms"] > 0
    assert diagnostics["error_context_rms"] > 0


def test_perfect_predictive_observation_has_zero_initial_nll() -> None:
    module = _predictive(error_context=False)
    hidden_states, _, _ = _states()

    corrected, error_context, diagnostics = module(
        hidden_states,
        hidden_states.clone(),
        context=_context(),
    )

    assert torch.equal(corrected, hidden_states)
    assert error_context is None
    torch.testing.assert_close(
        diagnostics["nll_per_example"],
        torch.zeros(hidden_states.shape[0]),
        atol=1e-7,
        rtol=0,
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    (
        ({"hidden_size": 0}, "positive"),
        ({"rank": 0}, "positive"),
        ({"prefix_tokens": -1}, "grid_tokens"),
        ({"grid_tokens": 15}, "square grid"),
    ),
)
def test_predictive_coding_rejects_invalid_configuration(
    updates: dict,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _predictive(**updates)


def test_residual_modules_validate_forward_shapes_and_calls() -> None:
    attention = _attention()
    predictive = _predictive()
    hidden_states, current_states, anchor = _states()

    with pytest.raises(ValueError, match="equal shapes"):
        attention(
            hidden_states[:, :-1],
            current_states,
            anchor=anchor,
            history=[],
            context=_context(),
        )
    with pytest.raises(ValueError, match="out of range"):
        attention(
            hidden_states,
            current_states,
            anchor=anchor,
            history=[],
            context=_context(loop_call=TOTAL_LOOP_CALLS),
        )
    with pytest.raises(ValueError, match="equal shapes"):
        predictive(
            hidden_states[:, :-1],
            current_states,
            context=_context(),
        )
