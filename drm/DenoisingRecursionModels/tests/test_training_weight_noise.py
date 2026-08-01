from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from models.layers import CastedLinear
from models.recursive_reasoning.rm import (
    RecurrentBlock,
    _training_weight_noise_scale,
)


class _ToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = CastedLinear(4, 4, bias=False)

    def forward(self, *, hidden_states: torch.Tensor, **_kwargs) -> torch.Tensor:
        return self.proj(hidden_states)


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


@pytest.mark.parametrize("relative_std", [-1.0, float("inf")])
def test_training_weight_noise_rejects_invalid_scale(relative_std: float) -> None:
    layer = CastedLinear(2, 2, bias=False)
    with pytest.raises(ValueError):
        layer.set_training_weight_noise(relative_std=relative_std, seed=0)
