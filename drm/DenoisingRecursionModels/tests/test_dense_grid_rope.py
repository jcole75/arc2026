from __future__ import annotations

from models.layers import Attention, RotaryEmbedding, apply_rotary_pos_emb
import pytest
import torch


HIDDEN_SIZE = 16
HEAD_DIM = 4
NUM_HEADS = 4
PREFIX_TOKENS = 2
GRID_TOKENS = 9
SEQ_LEN = PREFIX_TOKENS + GRID_TOKENS
ROPE_THETA = 10000.0


def _attention(
    *,
    grid_rope_residual: bool,
    grid_rope_fixed_mix: float | None = None,
    grid_rope_fixed_mode: str = "raw",
    grid_rope_fixed_amplitude_power: float = 1.0,
) -> Attention:
    return Attention(
        hidden_size=HIDDEN_SIZE,
        head_dim=HEAD_DIM,
        num_heads=NUM_HEADS,
        num_key_value_heads=NUM_HEADS,
        causal=False,
        grid_rope_residual=grid_rope_residual,
        grid_rope_fixed_mix=grid_rope_fixed_mix,
        grid_rope_fixed_mode=grid_rope_fixed_mode,
        grid_rope_fixed_amplitude_power=(
            grid_rope_fixed_amplitude_power
        ),
        grid_tokens=GRID_TOKENS,
        prefix_tokens=PREFIX_TOKENS,
        rope_theta=ROPE_THETA,
    )


def _cos_sin() -> tuple[torch.Tensor, torch.Tensor]:
    return RotaryEmbedding(
        dim=HEAD_DIM,
        max_position_embeddings=SEQ_LEN,
        base=ROPE_THETA,
    )()


def _upgraded_dense_state(
    dense: Attention,
    grid: Attention,
) -> dict[str, torch.Tensor]:
    state = dict(dense.state_dict())
    state["grid_rope_gate"] = grid.grid_rope_gate.detach().clone()
    return state


def test_zero_gate_upgraded_dense_checkpoint_matches_output() -> None:
    torch.manual_seed(7)
    dense = _attention(grid_rope_residual=False)
    grid = _attention(grid_rope_residual=True)

    incompatible = grid.load_state_dict(
        _upgraded_dense_state(dense, grid),
        strict=True,
    )
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    assert grid.grid_rope_gate.shape == (NUM_HEADS,)
    torch.testing.assert_close(
        grid.grid_rope_gate,
        torch.zeros(NUM_HEADS),
        rtol=0,
        atol=0,
    )

    hidden_states = torch.randn(3, SEQ_LEN, HIDDEN_SIZE)
    torch.testing.assert_close(
        grid(_cos_sin(), hidden_states),
        dense(_cos_sin(), hidden_states),
        rtol=0,
        atol=0,
    )


def test_zero_gate_preserves_bfloat16_attention_dtype_and_output() -> None:
    torch.manual_seed(13)
    dense = _attention(grid_rope_residual=False)
    grid = _attention(grid_rope_residual=True)
    grid.load_state_dict(_upgraded_dense_state(dense, grid), strict=True)
    hidden_states = torch.randn(2, SEQ_LEN, HIDDEN_SIZE, dtype=torch.bfloat16)

    dense_output = dense(_cos_sin(), hidden_states)
    grid_output = grid(_cos_sin(), hidden_states)

    assert grid_output.dtype == torch.bfloat16
    torch.testing.assert_close(grid_output, dense_output, rtol=0, atol=0)


def test_grid_gate_interpolates_each_head_and_keeps_prefix_on_1d_rope() -> None:
    attention = _attention(grid_rope_residual=True)
    query = torch.randn(2, SEQ_LEN, NUM_HEADS, HEAD_DIM)
    key = torch.randn(2, SEQ_LEN, NUM_HEADS, HEAD_DIM)
    cos, sin = _cos_sin()
    query_1d, key_1d = apply_rotary_pos_emb(query, key, cos, sin)
    query_2d, key_2d = apply_rotary_pos_emb(
        query[:, PREFIX_TOKENS:],
        key[:, PREFIX_TOKENS:],
        attention._grid_rope_cos_cached,
        attention._grid_rope_sin_cached,
    )
    gates = torch.tensor([0.0, 0.25, 0.5, 1.0])
    with torch.no_grad():
        attention.grid_rope_gate.copy_(gates)

    actual_query, actual_key = attention._apply_grid_rope_residual(
        query,
        key,
        cos,
        sin,
    )

    torch.testing.assert_close(
        actual_query[:, :PREFIX_TOKENS],
        query_1d[:, :PREFIX_TOKENS],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        actual_key[:, :PREFIX_TOKENS],
        key_1d[:, :PREFIX_TOKENS],
        rtol=0,
        atol=0,
    )
    blend = gates.view(1, 1, NUM_HEADS, 1)
    expected_query_grid = query_1d[:, PREFIX_TOKENS:] + blend * (
        query_2d - query_1d[:, PREFIX_TOKENS:]
    )
    expected_key_grid = key_1d[:, PREFIX_TOKENS:] + blend * (
        key_2d - key_1d[:, PREFIX_TOKENS:]
    )
    torch.testing.assert_close(
        actual_query[:, PREFIX_TOKENS:],
        expected_query_grid,
        rtol=2e-6,
        atol=3e-7,
    )
    torch.testing.assert_close(
        actual_key[:, PREFIX_TOKENS:],
        expected_key_grid,
        rtol=2e-6,
        atol=3e-7,
    )


def test_grid_rope_cache_assigns_separate_row_and_column_rotation_pairs() -> None:
    attention = _attention(grid_rope_residual=True)
    grid_cos = attention._grid_rope_cos_cached
    grid_sin = attention._grid_rope_sin_cached

    # Flat positions 0 and 1 share row 0 but occupy columns 0 and 1.
    torch.testing.assert_close(grid_cos[0, (0, 2)], grid_cos[1, (0, 2)])
    torch.testing.assert_close(grid_sin[0, (0, 2)], grid_sin[1, (0, 2)])
    assert not torch.equal(grid_cos[0, (1, 3)], grid_cos[1, (1, 3)])

    # Flat positions 0 and 3 share column 0 but occupy rows 0 and 1.
    torch.testing.assert_close(grid_cos[0, (1, 3)], grid_cos[3, (1, 3)])
    torch.testing.assert_close(grid_sin[0, (1, 3)], grid_sin[3, (1, 3)])
    assert not torch.equal(grid_cos[0, (0, 2)], grid_cos[3, (0, 2)])


def test_zero_initialized_grid_gate_receives_gradient() -> None:
    torch.manual_seed(11)
    attention = _attention(grid_rope_residual=True)
    output = attention(
        _cos_sin(),
        torch.randn(2, SEQ_LEN, HIDDEN_SIZE),
    )
    output.square().mean().backward()

    assert attention.grid_rope_gate.grad is not None
    assert torch.isfinite(attention.grid_rope_gate.grad).all()
    assert attention.grid_rope_gate.grad.abs().sum() > 0


def test_fixed_zero_mix_exactly_preserves_dense_rope_without_parameters() -> None:
    dense = _attention(grid_rope_residual=False)
    fixed = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=0.0,
    )
    fixed.load_state_dict(dense.state_dict(), strict=True)
    hidden_states = torch.randn(2, SEQ_LEN, HIDDEN_SIZE)

    assert fixed.grid_rope_gate is None
    torch.testing.assert_close(
        fixed(_cos_sin(), hidden_states),
        dense(_cos_sin(), hidden_states),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("mix", "power"),
    ((0.5, 0.0), (0.0, 1.0), (1.0, 1.0)),
)
def test_amplitude_control_endpoints_exactly_preserve_dense_rope(
    mix: float,
    power: float,
) -> None:
    dense = _attention(grid_rope_residual=False)
    control = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=mix,
        grid_rope_fixed_mode="amplitude_1d",
        grid_rope_fixed_amplitude_power=power,
    )
    control.load_state_dict(dense.state_dict(), strict=True)
    hidden_states = torch.randn(2, SEQ_LEN, HIDDEN_SIZE)

    torch.testing.assert_close(
        control(_cos_sin(), hidden_states),
        dense(_cos_sin(), hidden_states),
        rtol=0,
        atol=0,
    )


def test_fixed_full_grid_rope_keeps_prefix_and_rotates_suffix_in_2d() -> None:
    attention = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=1.0,
    )
    query = torch.randn(2, SEQ_LEN, NUM_HEADS, HEAD_DIM)
    key = torch.randn(2, SEQ_LEN, NUM_HEADS, HEAD_DIM)
    cos, sin = _cos_sin()
    actual_query, actual_key = attention._apply_fixed_grid_rope(
        query,
        key,
        cos,
        sin,
    )
    prefix_query, prefix_key = apply_rotary_pos_emb(
        query[:, :PREFIX_TOKENS],
        key[:, :PREFIX_TOKENS],
        cos[:PREFIX_TOKENS],
        sin[:PREFIX_TOKENS],
    )
    grid_query, grid_key = apply_rotary_pos_emb(
        query[:, PREFIX_TOKENS:],
        key[:, PREFIX_TOKENS:],
        attention._grid_rope_cos_cached,
        attention._grid_rope_sin_cached,
    )

    torch.testing.assert_close(
        actual_query,
        torch.cat((prefix_query, grid_query), dim=1),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        actual_key,
        torch.cat((prefix_key, grid_key), dim=1),
        rtol=0,
        atol=0,
    )


def test_fixed_mix_modes_disambiguate_phase_and_amplitude() -> None:
    raw = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=0.5,
        grid_rope_fixed_mode="raw",
    )
    unit = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=0.5,
        grid_rope_fixed_mode="unit",
    )
    amplitude = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=0.5,
        grid_rope_fixed_mode="amplitude_1d",
    )
    cos, sin = _cos_sin()
    raw_cos, raw_sin = raw._fixed_grid_rope_cache(cos, sin)
    unit_cos, unit_sin = unit._fixed_grid_rope_cache(cos, sin)
    amplitude_cos, amplitude_sin = amplitude._fixed_grid_rope_cache(
        cos,
        sin,
    )
    raw_magnitude = torch.sqrt(raw_cos.square() + raw_sin.square())

    torch.testing.assert_close(
        torch.sqrt(unit_cos.square() + unit_sin.square()),
        torch.ones_like(unit_cos),
    )
    torch.testing.assert_close(
        torch.sqrt(
            amplitude_cos.square() + amplitude_sin.square()
        ),
        raw_magnitude,
    )
    torch.testing.assert_close(
        amplitude_cos,
        cos * raw_magnitude,
    )
    torch.testing.assert_close(
        amplitude_sin,
        sin * raw_magnitude,
    )
    assert torch.any(raw_magnitude[PREFIX_TOKENS:] < 0.999)


@pytest.mark.parametrize("power", (0.0, 0.5, 1.0, 2.0))
def test_amplitude_power_controls_only_mask_strength(power: float) -> None:
    attention = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=0.5,
        grid_rope_fixed_mode="amplitude_1d",
        grid_rope_fixed_amplitude_power=power,
    )
    raw = _attention(
        grid_rope_residual=False,
        grid_rope_fixed_mix=0.5,
        grid_rope_fixed_mode="raw",
    )
    cos, sin = _cos_sin()
    actual_cos, actual_sin = attention._fixed_grid_rope_cache(cos, sin)
    raw_cos, raw_sin = raw._fixed_grid_rope_cache(cos, sin)
    raw_magnitude = torch.sqrt(raw_cos.square() + raw_sin.square())
    expected_magnitude = (
        torch.ones_like(raw_magnitude)
        if power == 0
        else raw_magnitude.pow(power)
    )

    torch.testing.assert_close(actual_cos, cos * expected_magnitude)
    torch.testing.assert_close(actual_sin, sin * expected_magnitude)


@pytest.mark.parametrize(
    "kwargs",
    (
        {
            "grid_rope_residual": True,
            "grid_rope_fixed_mix": 0.5,
        },
        {
            "grid_rope_residual": False,
            "grid_rope_fixed_mix": -0.1,
        },
        {
            "grid_rope_residual": False,
            "grid_rope_fixed_mix": 1.1,
        },
        {
            "grid_rope_residual": False,
            "grid_rope_fixed_mix": 0.5,
            "grid_rope_fixed_mode": "unknown",
        },
        {
            "grid_rope_residual": False,
            "grid_rope_fixed_mode": "unit",
        },
        {
            "grid_rope_residual": False,
            "grid_rope_fixed_mix": 0.5,
            "grid_rope_fixed_mode": "amplitude_1d",
            "grid_rope_fixed_amplitude_power": -0.1,
        },
        {
            "grid_rope_residual": False,
            "grid_rope_fixed_mix": 0.5,
            "grid_rope_fixed_mode": "raw",
            "grid_rope_fixed_amplitude_power": 0.5,
        },
    ),
)
def test_grid_rope_rejects_invalid_interpolation_modes(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        _attention(**kwargs)


@pytest.mark.parametrize(
    ("head_dim", "grid_tokens", "match"),
    (
        (6, 9, "head_dim divisible by 4"),
        (4, 8, "grid_tokens must be square"),
        (4, 0, "grid_tokens must be positive"),
    ),
)
def test_grid_rope_rejects_invalid_geometry(
    head_dim: int,
    grid_tokens: int,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        Attention(
            hidden_size=24,
            head_dim=head_dim,
            num_heads=4,
            num_key_value_heads=4,
            grid_rope_residual=True,
            grid_tokens=grid_tokens,
        )


def test_grid_rope_rejects_mismatched_runtime_sequence_length() -> None:
    attention = _attention(grid_rope_residual=True)
    wrong_seq_len = SEQ_LEN - 1
    cos_sin = RotaryEmbedding(
        dim=HEAD_DIM,
        max_position_embeddings=wrong_seq_len,
        base=ROPE_THETA,
    )()

    with pytest.raises(ValueError, match="expected 11 tokens, got 10"):
        attention(
            cos_sin,
            torch.randn(2, wrong_seq_len, HIDDEN_SIZE),
        )
