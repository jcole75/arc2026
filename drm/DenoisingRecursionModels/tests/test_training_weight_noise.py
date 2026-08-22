from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from models.layers import CastedLinear
from models.recursive_reasoning.rm import (
    RecurrentBlock,
    _explicit_recurrent_weight_noise_controls,
    _training_weight_noise_scale,
)


class _ToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = CastedLinear(4, 4, bias=False)

    def forward(self, *, hidden_states: torch.Tensor, **_kwargs) -> torch.Tensor:
        return self.proj(hidden_states)


class _ScopedToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.proj = CastedLinear(4, 4, bias=False)
        self.mlp = nn.Module()
        self.mlp.proj = CastedLinear(4, 4, bias=False)


def test_training_weight_noise_is_coherent_differentiable_and_nonpersistent() -> None:
    torch.manual_seed(3)
    layer = CastedLinear(5, 7, bias=False)
    inputs = torch.randn(2, 5, requires_grad=True)
    clean = layer(inputs)
    original = layer.weight.detach().clone()

    layer.set_training_weight_noise(relative_std=0.01, seed=11)
    noisy_first = layer(inputs)
    noisy_second = layer(inputs)
    torch.testing.assert_close(noisy_first, noisy_second, rtol=0, atol=0)
    assert not torch.equal(clean, noisy_first)
    torch.testing.assert_close(layer.weight, original, rtol=0, atol=0)
    assert "_training_weight_noise" not in layer.state_dict()

    noisy_first.square().mean().backward()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()

    layer.set_training_weight_noise(relative_std=0.0, seed=0)
    torch.testing.assert_close(layer(inputs), clean, rtol=0, atol=0)


def test_recurrent_block_uses_distinct_seeded_noise_per_matrix() -> None:
    block = RecurrentBlock(
        [_ToyLayer(), _ToyLayer()],
        hidden_size=4,
    )
    block.set_training_weight_noise(relative_std=0.03, seed=19)
    first = block.layers[0].proj._training_weight_noise
    second = block.layers[1].proj._training_weight_noise
    assert first.shape == second.shape == (4, 4)
    assert not torch.equal(first, second)

    before = first.clone(), second.clone()
    block.set_training_weight_noise(relative_std=0.03, seed=19)
    torch.testing.assert_close(first, before[0], rtol=0, atol=0)
    torch.testing.assert_close(second, before[1], rtol=0, atol=0)

    block.set_training_weight_noise(relative_std=0.03, seed=20)
    assert not torch.equal(block.layers[0].proj._training_weight_noise, before[0])


def test_recurrent_block_scale_change_reuses_each_seeded_direction() -> None:
    block = RecurrentBlock(
        [_ToyLayer(), _ToyLayer()],
        hidden_size=4,
    )
    block.set_training_weight_noise(relative_std=0.03, seed=19)
    full_scale = [
        layer.proj._training_weight_noise.clone()
        for layer in block.layers
    ]

    block.set_training_weight_noise(relative_std=0.01, seed=19)
    for layer, original in zip(block.layers, full_scale):
        torch.testing.assert_close(
            layer.proj._training_weight_noise,
            original / 3.0,
            rtol=2e-6,
            atol=2e-8,
        )


def test_recurrent_block_mlp_scope_leaves_attention_clean() -> None:
    block = RecurrentBlock([_ScopedToyLayer()], hidden_size=4)
    block.set_training_weight_noise(relative_std=0.03, seed=19, scope="mlp")

    assert block.layers[0].self_attn.proj._training_weight_noise.numel() == 0
    assert block.layers[0].mlp.proj._training_weight_noise.shape == (4, 4)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 0.0),
        (50, 0.005),
        (100, 0.01),
        (3000, 0.01),
        (3500, 0.005),
        (4000, 0.0),
        (4500, 0.0),
    ],
)
def test_training_weight_noise_schedule(step: int, expected: float) -> None:
    config = types.SimpleNamespace(
        training_recurrent_weight_noise_relative_std=0.01,
        training_recurrent_weight_noise_warmup_steps=100,
        training_recurrent_weight_noise_anneal_start_step=3000,
        training_recurrent_weight_noise_anneal_end_step=4000,
    )
    assert _training_weight_noise_scale(config, step) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("global_step", "expected"),
    [
        (1_749_999, 0.0),
        (1_750_000, 0.0),
        (1_750_050, 0.005),
        (1_750_100, 0.01),
        (1_753_000, 0.01),
        (1_753_500, 0.005),
        (1_754_000, 0.0),
    ],
)
def test_training_weight_noise_schedule_can_be_relative_to_resume_step(
    global_step: int,
    expected: float,
) -> None:
    config = types.SimpleNamespace(
        training_recurrent_weight_noise_relative_std=0.01,
        training_recurrent_weight_noise_schedule_offset_step=1_750_000,
        training_recurrent_weight_noise_warmup_steps=100,
        training_recurrent_weight_noise_anneal_start_step=3000,
        training_recurrent_weight_noise_anneal_end_step=4000,
    )
    assert _training_weight_noise_scale(config, global_step) == pytest.approx(expected)


@pytest.mark.parametrize("relative_std", [-1.0, float("inf")])
def test_training_weight_noise_rejects_invalid_scale(relative_std: float) -> None:
    layer = CastedLinear(2, 2, bias=False)
    with pytest.raises(ValueError):
        layer.set_training_weight_noise(relative_std=relative_std, seed=0)


def test_explicit_recurrent_weight_noise_controls_are_batch_coherent() -> None:
    controls = _explicit_recurrent_weight_noise_controls(
        {
            "coherent_recurrent_weight_noise_relative_std": torch.full((4,), 0.001),
            "coherent_recurrent_weight_noise_seed": torch.full(
                (4,), 29, dtype=torch.long
            ),
        },
        batch_size=4,
    )

    assert controls is not None
    assert controls[0] == pytest.approx(0.001)
    assert controls[1:] == (29, "all")


def test_explicit_recurrent_weight_noise_controls_accept_mlp_scope() -> None:
    controls = _explicit_recurrent_weight_noise_controls(
        {
            "coherent_recurrent_weight_noise_relative_std": torch.full((2,), 0.001),
            "coherent_recurrent_weight_noise_seed": torch.full((2,), 7),
            "coherent_recurrent_weight_noise_scope": torch.ones(2, dtype=torch.long),
        },
        batch_size=2,
    )
    assert controls is not None and controls[1:] == (7, "mlp")


def test_explicit_recurrent_weight_noise_controls_are_optional() -> None:
    assert _explicit_recurrent_weight_noise_controls({}, batch_size=3) is None


@pytest.mark.parametrize(
    "batch",
    [
        {
            "coherent_recurrent_weight_noise_relative_std": torch.ones(2),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.ones(3),
            "coherent_recurrent_weight_noise_seed": torch.ones(2, dtype=torch.long),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.tensor([0.1, 0.2]),
            "coherent_recurrent_weight_noise_seed": torch.tensor([1, 1]),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.tensor([0.1, 0.1]),
            "coherent_recurrent_weight_noise_seed": torch.tensor([1, 2]),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.tensor([-0.1, -0.1]),
            "coherent_recurrent_weight_noise_seed": torch.tensor([1, 1]),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.tensor([0.1, 0.1]),
            "coherent_recurrent_weight_noise_seed": torch.tensor([-1, -1]),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.tensor([0.1, 0.1]),
            "coherent_recurrent_weight_noise_seed": torch.tensor([1, 1]),
            "coherent_recurrent_weight_noise_scope": torch.tensor([0, 1]),
        },
        {
            "coherent_recurrent_weight_noise_relative_std": torch.tensor([0.1, 0.1]),
            "coherent_recurrent_weight_noise_seed": torch.tensor([1, 1]),
            "coherent_recurrent_weight_noise_scope": torch.tensor([2, 2]),
        },
    ],
)
def test_explicit_recurrent_weight_noise_controls_reject_invalid_batches(
    batch: dict[str, torch.Tensor],
) -> None:
    with pytest.raises(ValueError):
        _explicit_recurrent_weight_noise_controls(batch, batch_size=2)
