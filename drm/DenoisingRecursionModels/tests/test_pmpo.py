from __future__ import annotations

import math

import pytest
import torch

from models.drm_rl import pmpo_clip_aware_ess_surrogate


def test_pmpo_no_saturation_reaches_aggressive_upper_exponent() -> None:
    old = torch.zeros(2, 4)
    new = torch.tensor(
        [
            [-1.0, -0.2, 0.4, 1.2],
            [-0.7, 0.1, 0.3, 0.9],
        ]
    )
    advantages = torch.tensor([1.0, -1.0])

    surrogate, diagnostics = pmpo_clip_aware_ess_surrogate(
        new,
        old,
        advantages,
        log_clip=10.0,
        ess_clip_threshold=10.0,
    )

    assert surrogate.shape == (2,)
    assert float(diagnostics["pmpo_clip_fraction"]) == 0.0
    assert float(diagnostics["pmpo_p_min"]) > 0.989
    assert float(diagnostics["pmpo_p_max"]) < 0.991


def test_pmpo_full_saturation_reaches_conservative_lower_exponent() -> None:
    old = torch.zeros(2, 4)
    new = torch.tensor(
        [
            [-0.4, -0.2, 0.2, 0.4],
            [-0.5, -0.3, 0.3, 0.5],
        ]
    )
    advantages = torch.tensor([1.0, -1.0])

    _surrogate, diagnostics = pmpo_clip_aware_ess_surrogate(
        new,
        old,
        advantages,
        log_clip=1.0,
        ess_clip_threshold=0.1,
    )

    assert float(diagnostics["pmpo_clip_fraction"]) == 1.0
    assert float(diagnostics["pmpo_target_ess_fraction"]) == 1.0
    assert 0.01 < float(diagnostics["pmpo_p_mean"]) < 0.011
    assert float(diagnostics["pmpo_achieved_ess_fraction"]) > 0.9999


def test_pmpo_sign_corrected_clipping_only_limits_harmful_direction() -> None:
    old = torch.zeros(4, 1)
    new = torch.tensor([[-1.0], [1.0], [1.0], [-1.0]])
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0])

    surrogate, diagnostics = pmpo_clip_aware_ess_surrogate(
        new,
        old,
        advantages,
        log_clip=0.4,
        ess_clip_threshold=10.0,
    )

    expected = torch.tensor(
        [math.exp(-0.4), math.exp(1.0), -math.exp(0.4), -math.exp(-1.0)]
    )
    torch.testing.assert_close(surrogate, expected)
    assert float(diagnostics["pmpo_action_clipped_fraction"]) == 0.5


def test_pmpo_exponent_selection_is_detached_but_policy_gradient_is_live() -> None:
    old = torch.zeros(2, 4)
    new = torch.tensor(
        [[-0.2, -0.05, 0.1, 0.3], [-0.3, -0.1, 0.05, 0.2]],
        requires_grad=True,
    )
    advantages = torch.tensor([1.0, -0.7])

    surrogate, diagnostics = pmpo_clip_aware_ess_surrogate(
        new,
        old,
        advantages,
        log_clip=0.4,
        ess_clip_threshold=0.1,
    )
    (-surrogate.mean()).backward()

    assert new.grad is not None
    assert bool(torch.isfinite(new.grad).all())
    assert float(new.grad.abs().sum()) > 0
    for value in diagnostics.values():
        assert not value.requires_grad


def test_pmpo_active_diagnostics_exclude_zero_advantage_rows() -> None:
    old = torch.zeros(2, 2)
    new = torch.tensor([[-1.0, 0.2], [-2.0, 2.0]])
    advantages = torch.tensor([1.0, 0.0])

    surrogate, diagnostics = pmpo_clip_aware_ess_surrogate(
        new,
        old,
        advantages,
        log_clip=0.4,
        ess_clip_threshold=0.1,
    )

    assert surrogate[1] == 0
    assert float(diagnostics["pmpo_active_row_fraction"]) == 0.5
    # Only the negative action of the positive-advantage active row clips.
    assert float(diagnostics["pmpo_action_clipped_fraction"]) == 0.5
    assert float(diagnostics["pmpo_active_clip_fraction"]) == 1.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"log_clip": 0.0}, "log clip"),
        ({"log_clip": 0.4, "ess_clip_threshold": -0.1}, "ESS clip"),
        ({"log_clip": 0.4, "p_min": 0.0}, "exponent bounds"),
        ({"log_clip": 0.4, "p_max": 4.1}, "exponent bounds"),
        ({"log_clip": 0.4, "bisection_steps": 0}, "bisection"),
    ],
)
def test_pmpo_rejects_invalid_hyperparameters(
    kwargs: dict[str, float | int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        pmpo_clip_aware_ess_surrogate(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.ones(2),
            **kwargs,
        )


def test_pmpo_rejects_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="matching"):
        pmpo_clip_aware_ess_surrogate(
            torch.zeros(2, 3),
            torch.zeros(2, 2),
            torch.ones(2),
            log_clip=0.4,
        )


def test_pmpo_supports_paper_appendix_extended_upper_bound() -> None:
    _surrogate, diagnostics = pmpo_clip_aware_ess_surrogate(
        torch.tensor([[-1.0, -0.2, 0.4, 1.2]]),
        torch.zeros(1, 4),
        torch.ones(1),
        log_clip=10.0,
        ess_clip_threshold=10.0,
        p_max=2.0,
    )

    assert 1.998 < float(diagnostics["pmpo_active_p_mean"]) < 2.0
    assert float(diagnostics["pmpo_active_upper_bound_fraction"]) == 1.0
    with pytest.raises(ValueError, match="advantages"):
        pmpo_clip_aware_ess_surrogate(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.ones(3),
            log_clip=0.4,
        )
