from types import SimpleNamespace

import pytest

from pretrain import (
    PretrainConfig,
    compute_lr,
    linear_schedule_with_warmup_lr_lambda,
)


def test_linear_no_warmup_decays_from_peak_to_floor() -> None:
    values = [
        linear_schedule_with_warmup_lr_lambda(
            step,
            base_lr=6e-5,
            num_warmup_steps=0,
            num_training_steps=100,
            min_ratio=0.1,
        )
        for step in (0, 50, 100, 150)
    ]
    assert values == pytest.approx([6e-5, 3.3e-5, 6e-6, 6e-6])


def test_linear_warmup_reaches_peak_then_decays() -> None:
    values = [
        linear_schedule_with_warmup_lr_lambda(
            step,
            base_lr=6e-5,
            num_warmup_steps=20,
            num_training_steps=100,
            min_ratio=0.1,
        )
        for step in (0, 10, 20, 60, 100)
    ]
    assert values == pytest.approx([0.0, 3e-5, 6e-5, 3.3e-5, 6e-6])


def test_compute_lr_constant_ignores_progress() -> None:
    config = SimpleNamespace(
        lr_schedule="constant",
        lr_schedule_offset_step=0,
        lr_warmup_steps=0,
        lr_min_ratio=0.1,
        lr_warmup_start_ratio=0.0,
    )
    for step in (0, 100, 1_000):
        state = SimpleNamespace(step=step, total_steps=1_000)
        assert compute_lr(3e-5, config, state) == pytest.approx(3e-5)


def test_schedule_default_remains_cosine() -> None:
    assert PretrainConfig.model_fields["lr_schedule"].default == "cosine"
