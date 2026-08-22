from __future__ import annotations

import types

import pytest
import torch

from models.losses import (
    focal_loss_diagnostics,
    focal_gamma_for_batch,
    softmax_cross_entropy,
    weighted_token_loss,
)
from models.recursive_reasoning.rm import _cycle_weight_noise_scale


def _config(*, gamma: float = 2.0, start: int = 0, ramp: int = 0):
    return types.SimpleNamespace(
        focal_loss_gamma=gamma,
        focal_loss_start_step=start,
        focal_loss_ramp_steps=ramp,
    )


@pytest.mark.parametrize(
    ("step", "expected"),
    [(0, 0.0), (749, 0.0), (750, 0.0), (875, 1.0), (1000, 2.0)],
)
def test_focal_gamma_late_ramp_is_optimizer_step_based(
    step: int, expected: float
) -> None:
    batch = {"focal_loss_train_step": torch.full((4,), step)}
    assert focal_gamma_for_batch(
        _config(start=750, ramp=250), batch, training=True
    ) == pytest.approx(expected)


def test_focal_gamma_is_disabled_during_evaluation() -> None:
    assert focal_gamma_for_batch(
        _config(), {}, training=False
    ) == 0.0


def test_focal_modulation_downweights_easy_tokens_more() -> None:
    logits = torch.tensor([[[8.0, 0.0], [0.2, 0.0]]])
    labels = torch.tensor([[0, 0]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    plain, _ = weighted_token_loss(
        softmax_cross_entropy,
        logits,
        labels,
        mask,
        eos_loss_weight=1.0,
    )
    focal, _ = weighted_token_loss(
        softmax_cross_entropy,
        logits,
        labels,
        mask,
        eos_loss_weight=1.0,
        focal_gamma=2.0,
    )
    assert torch.isfinite(focal).all()
    assert focal.item() != pytest.approx(plain.item())
    token_loss = softmax_cross_entropy(logits, labels, valid_mask=mask)
    raw_weights = (1.0 - torch.exp(-token_loss)).pow(2.0)
    ratios = raw_weights / raw_weights.mean(dim=-1, keepdim=True)
    assert ratios[0, 0] < ratios[0, 1]
    assert ratios.mean().item() == pytest.approx(1.0)


def test_focal_factor_retains_its_gradient_path() -> None:
    logits = torch.tensor([[[1.0, 0.0], [0.2, 0.0]]], requires_grad=True)
    labels = torch.tensor([[0, 0]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    focal, _ = weighted_token_loss(
        softmax_cross_entropy,
        logits,
        labels,
        mask,
        eos_loss_weight=1.0,
        focal_gamma=2.0,
    )
    focal.sum().backward()
    focal_gradient = logits.grad.detach().clone()

    detached_logits = logits.detach().clone().requires_grad_(True)
    token_loss = softmax_cross_entropy(detached_logits, labels, valid_mask=mask)
    detached_weights = (1.0 - torch.exp(-token_loss.detach())).pow(2.0)
    detached_weights = detached_weights / detached_weights.mean(
        dim=-1, keepdim=True
    )
    (token_loss * detached_weights).mean().backward()
    assert not torch.allclose(focal_gradient, detached_logits.grad)


def test_focal_diagnostics_report_concentration() -> None:
    logits = torch.tensor([[[8.0, 0.0], [0.2, 0.0]]])
    labels = torch.tensor([[0, 0]])
    diagnostics = focal_loss_diagnostics(
        softmax_cross_entropy,
        logits,
        labels,
        torch.ones_like(labels, dtype=torch.bool),
        focal_gamma=2.0,
    )
    assert diagnostics["focal_target_probability"].item() > 0.5
    assert diagnostics["focal_weight_max"].item() > 1.0
    assert diagnostics["focal_weight_above_one_fraction"].item() == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("step", "write_mode", "noisy_cycles", "expected"),
    [
        (0, False, 0, 0.01),
        (3, True, 0, 0.01),
        (0, False, 1, 0.01),
        (1, False, 1, 0.0),
        (0, True, 1, 0.0),
        (1, False, 2, 0.01),
        (2, False, 2, 0.0),
    ],
)
def test_cycle_weight_noise_clean_tail(
    step: int, write_mode: bool, noisy_cycles: int, expected: float
) -> None:
    assert _cycle_weight_noise_scale(
        0.01,
        think_step=step,
        write_mode=write_mode,
        noisy_think_cycles=noisy_cycles,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("noisy_cycles", "expected_pattern"),
    [
        (1, [0.01, 0.0, 0.0, 0.0, 0.0] * 3),
        (2, [0.01, 0.01, 0.0, 0.0, 0.0] * 3),
    ],
)
def test_cycle_weight_noise_pattern_repeats_with_clean_write_per_h_cycle(
    noisy_cycles: int,
    expected_pattern: list[float],
) -> None:
    actual = []
    for _h_cycle in range(3):
        actual.extend(
            _cycle_weight_noise_scale(
                0.01,
                think_step=l_cycle,
                write_mode=False,
                noisy_think_cycles=noisy_cycles,
            )
            for l_cycle in range(4)
        )
        actual.append(
            _cycle_weight_noise_scale(
                0.01,
                think_step=4,
                write_mode=True,
                noisy_think_cycles=noisy_cycles,
            )
        )
    assert actual == pytest.approx(expected_pattern)
