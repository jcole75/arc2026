from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from drm_optimizers import (
    PortableAdamATan2,
    make_dense_optimizer,
    split_muon_parameters,
)


def test_portable_adam_atan2_matches_published_first_step() -> None:
    parameter = nn.Parameter(torch.tensor([1.0, -2.0]))
    parameter.grad = torch.tensor([0.5, -0.25])
    optimizer = PortableAdamATan2(
        [parameter],
        lr=0.1,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    optimizer.step()

    exp_avg = torch.tensor([0.05, -0.025])
    exp_avg_sq = torch.tensor([0.0125, 0.003125])
    denominator = exp_avg_sq.sqrt() / math.sqrt(0.05)
    expected = torch.tensor([1.0, -2.0]) * (1 - 0.1 * 0.01)
    expected -= (0.1 / 0.1) * torch.atan2(exp_avg, denominator)
    torch.testing.assert_close(parameter, expected)


class _TinyDRM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.hidden = nn.Linear(4, 4)
        self.conv = nn.Conv2d(4, 4, 3)
        self.lm_head = nn.Linear(4, 8, bias=False)


def test_muon_split_uses_only_hidden_matrix_and_conv_weights() -> None:
    model = _TinyDRM()
    muon, auxiliary = split_muon_parameters(model)
    names = {id(parameter): name for name, parameter in model.named_parameters()}

    assert {names[id(parameter)] for parameter in muon} == {
        "hidden.weight",
        "conv.weight",
    }
    assert {id(parameter) for parameter in muon}.isdisjoint(
        {id(parameter) for parameter in auxiliary}
    )
    assert len(muon) + len(auxiliary) == len(list(model.parameters()))


def test_adamw_optimizer_selection() -> None:
    optimizer = make_dense_optimizer(
        _TinyDRM(),
        optimizer_name="adamw",
        lr=1.0e-3,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        muon_lr=0.02,
        muon_momentum=0.95,
    )
    assert optimizer.backend == "torch_adamw"


def test_adam_atan2_optimizer_selection() -> None:
    optimizer = make_dense_optimizer(
        _TinyDRM(),
        optimizer_name="adam_atan2",
        lr=1.0e-3,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        muon_lr=0.02,
        muon_momentum=0.95,
    )
    assert optimizer.backend in {"native_cuda", "portable_torch"}


def test_muon_preserves_hidden_to_auxiliary_lr_ratio() -> None:
    optimizer = make_dense_optimizer(
        _TinyDRM(),
        optimizer_name="muon",
        lr=3.0e-4,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        muon_lr=0.02,
        muon_momentum=0.95,
    )
    scales = {
        bool(group["use_muon"]): group["_drm_lr_scale"]
        for group in optimizer.param_groups
    }
    assert scales[False] == 1.0
    assert scales[True] == pytest.approx(0.02 / 3.0e-4)


def test_muon_skips_inactive_parameters() -> None:
    model = _TinyDRM()
    optimizer = make_dense_optimizer(
        model,
        optimizer_name="muon",
        lr=3.0e-4,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        muon_lr=0.02,
        muon_momentum=0.95,
    )
    model.hidden.weight.grad = torch.ones_like(model.hidden.weight)
    model.conv.weight.grad = torch.ones_like(model.conv.weight)

    optimizer.step()

    assert optimizer.state[model.hidden.weight]["momentum_buffer"].count_nonzero()
    assert optimizer.state[model.conv.weight]["momentum_buffer"].count_nonzero()
