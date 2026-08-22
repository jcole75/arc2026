from __future__ import annotations

import pytest

from diffusion.schedulers import DiscreteScheduler


def test_default_inference_skew_preserves_historical_quadratic_timesteps() -> None:
    scheduler = DiscreteScheduler(
        num_train_timesteps=1000,
        num_inference_timesteps=16,
    )
    assert scheduler.get_timesteps() == scheduler.get_timesteps(2.0)
    assert scheduler.get_timesteps()[0] == 1000
    assert scheduler.get_timesteps()[-1] == 1


def test_inference_skew_changes_intermediate_schedule_but_not_endpoints() -> None:
    scheduler = DiscreteScheduler(
        num_train_timesteps=1000,
        num_inference_timesteps=16,
        inference_skew_exponent=1.0,
    )
    linear = scheduler.get_timesteps()
    quadratic = scheduler.get_timesteps(2.0)
    assert linear[0] == quadratic[0] == 1000
    assert linear[-1] == quadratic[-1] == 1
    assert linear[1:-1] != quadratic[1:-1]


@pytest.mark.parametrize("exponent", [0.0, -1.0, float("nan")])
def test_inference_skew_rejects_invalid_values(exponent: float) -> None:
    with pytest.raises(ValueError, match="skew exponent"):
        DiscreteScheduler(inference_skew_exponent=exponent)
