from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from models.inference_perturbations import (
    apply_fixed_recurrent_parameter_noise,
)


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = nn.Module()
        self.core.recurrent_block = nn.Module()
        self.core.recurrent_block.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(5, 7, bias=True),
                    nn.LayerNorm(7),
                    nn.Linear(7, 5, bias=False),
                ),
                nn.Linear(5, 5, bias=False),
            ]
        )
        self.core.embed_tokens = nn.Embedding(13, 5)
        self.core.q_head = nn.Linear(5, 2)


def test_zero_parameter_noise_is_bitwise_noop() -> None:
    torch.manual_seed(4)
    model = _ToyModel()
    before = copy.deepcopy(model.state_dict())

    report = apply_fixed_recurrent_parameter_noise(
        model,
        relative_std=0.0,
        seed=9,
    )

    assert report["tensor_count"] == 3
    assert report["realized_relative_rms"] == 0
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_parameter_noise_is_seeded_fixed_and_recurrent_only() -> None:
    torch.manual_seed(6)
    source = _ToyModel()
    first = copy.deepcopy(source)
    second = copy.deepcopy(source)

    first_report = apply_fixed_recurrent_parameter_noise(
        first,
        relative_std=0.01,
        seed=17,
    )
    second_report = apply_fixed_recurrent_parameter_noise(
        second,
        relative_std=0.01,
        seed=17,
    )

    assert first_report["realized_relative_rms"] == pytest.approx(
        second_report["realized_relative_rms"]
    )
    selected_names = {
        item["name"] for item in first_report["tensors"]
    }
    changed = []
    for name, source_value in source.state_dict().items():
        first_value = first.state_dict()[name]
        second_value = second.state_dict()[name]
        torch.testing.assert_close(first_value, second_value, rtol=0, atol=0)
        if name in selected_names:
            changed.append(not torch.equal(first_value, source_value))
        else:
            torch.testing.assert_close(
                first_value,
                source_value,
                rtol=0,
                atol=0,
            )
    assert changed and all(changed)


@pytest.mark.parametrize("relative_std", [-1.0, float("inf")])
def test_parameter_noise_rejects_invalid_scale(relative_std: float) -> None:
    with pytest.raises(ValueError):
        apply_fixed_recurrent_parameter_noise(
            _ToyModel(),
            relative_std=relative_std,
            seed=0,
        )
