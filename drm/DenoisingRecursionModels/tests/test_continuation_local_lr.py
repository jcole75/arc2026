from __future__ import annotations

from types import SimpleNamespace

import pytest

import pretrain


def _config(**overrides):
    values = {
        "lr_warmup_steps": 1_000,
        "lr_min_ratio": 0.6,
        "lr_schedule_offset_step": 1_600_000,
        "lr_warmup_start_ratio": 0.6,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_w1280_second_pass_schedule_starts_at_inherited_terminal_lr() -> None:
    state = SimpleNamespace(step=1_600_000, total_steps=3_200_000)
    assert pretrain.compute_lr(1.0e-5, _config(), state) == pytest.approx(6.0e-6)


def test_w1280_second_pass_schedule_warms_then_cosines_to_terminal_lr() -> None:
    config = _config()
    warm = SimpleNamespace(step=1_600_500, total_steps=3_200_000)
    peak = SimpleNamespace(step=1_601_000, total_steps=3_200_000)
    end = SimpleNamespace(step=3_200_000, total_steps=3_200_000)
    assert pretrain.compute_lr(1.0e-5, config, warm) == pytest.approx(8.0e-6)
    assert pretrain.compute_lr(1.0e-5, config, peak) == pytest.approx(1.0e-5)
    assert pretrain.compute_lr(1.0e-5, config, end) == pytest.approx(6.0e-6)


def test_default_schedule_is_backward_compatible() -> None:
    config = _config(
        lr_schedule_offset_step=0,
        lr_warmup_start_ratio=0.0,
        lr_min_ratio=0.1,
    )
    state = SimpleNamespace(step=500, total_steps=10_000)
    expected = pretrain.cosine_schedule_with_warmup_lr_lambda(
        500,
        base_lr=1.0e-4,
        num_warmup_steps=1_000,
        num_training_steps=10_000,
        min_ratio=0.1,
    )
    assert pretrain.compute_lr(1.0e-4, config, state) == expected
