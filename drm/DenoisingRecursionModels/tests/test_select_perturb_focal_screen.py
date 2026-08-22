import pytest

from scripts.select_perturb_focal_screen import select


def _row(arm, inference, p1, p2, p8, dense=0.8):
    return {
        "arm": arm,
        "inference": inference,
        "pass@1": p1,
        "pass@2": p2,
        "pass@8": p8,
        "dense_accuracy": dense,
    }


def test_selector_promotes_one_winner_per_family_without_pass2_regression():
    payload = {
        "rows": [
            _row("control", "clean", 0.10, 0.12, 0.14),
            _row("control", "noisy", 0.11, 0.12, 0.14),
            _row("noise_half", "clean", 0.09, 0.13, 0.16),
            _row("noise_half", "noisy", 0.12, 0.11, 0.18),
            _row("focal_full", "clean", 0.13, 0.11, 0.17),
            _row("focal2_final_quarter", "clean", 0.10, 0.12, 0.15),
        ]
    }
    result = select(payload)
    perturb = result["families"]["perturbation"]
    focal = result["families"]["focal"]
    assert perturb["promote"] is True
    assert perturb["winner"]["arm"] == "noise_half"
    assert focal["promote"] is True
    assert focal["winner"]["arm"] == "focal2_final_quarter"


def test_selector_rejects_better_deep_coverage_when_pass2_falls():
    payload = {
        "rows": [
            _row("control", "clean", 0.10, 0.12, 0.14),
            _row("control", "noisy", 0.10, 0.11, 0.20),
            _row("noise_cycle1", "clean", 0.12, 0.11, 0.21),
            _row("focal_full", "clean", 0.13, 0.11, 0.22),
        ]
    }
    result = select(payload)
    assert result["families"]["perturbation"]["promote"] is False
    assert result["families"]["focal"]["promote"] is False


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.1, 1.1, None])
def test_selector_fails_closed_on_invalid_ranking_metrics(invalid):
    payload = {
        "rows": [
            _row("control", "clean", 0.10, 0.12, 0.14),
            _row("control", "noisy", 0.10, invalid, 0.14),
            _row("noise_half", "clean", 0.10, 0.12, 0.14),
            _row("focal_full", "clean", 0.10, 0.12, 0.14),
        ]
    }
    with pytest.raises(ValueError):
        select(payload)


def test_selector_requires_exactly_one_clean_control_and_both_families():
    base = [
        _row("control", "clean", 0.10, 0.12, 0.14),
        _row("control", "noisy", 0.10, 0.12, 0.14),
        _row("noise_half", "clean", 0.10, 0.12, 0.14),
        _row("focal_full", "clean", 0.10, 0.12, 0.14),
    ]
    with pytest.raises(ValueError, match="exactly one clean control"):
        select({"rows": base + [base[0].copy()]})
    with pytest.raises(ValueError, match="no focal candidates"):
        select({"rows": base[:-1]})
