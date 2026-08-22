from __future__ import annotations

import pytest
from scripts.analyze_drm_recurrent_collapse import (
    _parse_mask_ratios,
    activation_spectrum_metrics,
    deterministic_activation_sample,
    linear_cka,
    transition_metrics,
)
import torch


def test_effective_rank_separates_rank_one_from_full_rank() -> None:
    generator = torch.Generator().manual_seed(7)
    vector = torch.randn(64, 1, generator=generator)
    direction = torch.randn(1, 32, generator=generator)
    rank_one = vector @ direction
    full_rank = torch.randn(64, 32, generator=generator)

    low = activation_spectrum_metrics(rank_one)
    high = activation_spectrum_metrics(full_rank)

    assert low["effective_rank"] == pytest.approx(1.0, rel=1e-5)
    assert low["rank_99pct"] == 1
    assert high["effective_rank"] > 10
    assert high["rank_99pct"] > 20


def test_feature_outlier_metric_detects_one_dominant_channel() -> None:
    generator = torch.Generator().manual_seed(9)
    activation = torch.randn(128, 16, generator=generator)
    baseline = activation_spectrum_metrics(activation)
    activation[:, 3] *= 100
    outlier = activation_spectrum_metrics(activation)

    assert outlier["max_to_median_feature_rms"] > 50
    assert outlier["max_to_median_feature_rms"] > baseline["max_to_median_feature_rms"] * 20
    assert outlier["top1_energy_fraction"] > 0.95


def test_linear_cka_is_invariant_to_orthogonal_feature_rotation() -> None:
    generator = torch.Generator().manual_seed(11)
    activation = torch.randn(80, 24, generator=generator)
    orthogonal, _ = torch.linalg.qr(torch.randn(24, 24, generator=generator))

    assert linear_cka(activation, activation @ orthogonal) == pytest.approx(1.0, abs=1e-10)
    assert linear_cka(activation, torch.randn(80, 24, generator=generator)) < 0.5


def test_transition_metrics_identify_repeated_and_changed_calls() -> None:
    generator = torch.Generator().manual_seed(13)
    activation = torch.randn(64, 20, generator=generator)
    repeated = transition_metrics(activation, activation.clone())
    changed = transition_metrics(activation, torch.randn(64, 20, generator=generator))

    assert repeated["linear_cka"] == pytest.approx(1.0, abs=1e-12)
    assert repeated["relative_update_rms"] == 0
    assert repeated["mean_row_cosine"] == pytest.approx(1.0, abs=1e-12)
    assert changed["relative_update_rms"] > 1
    assert changed["mean_row_cosine"] < 0.2


def test_activation_sketch_is_deterministic_and_evenly_spaced() -> None:
    activation = torch.arange(2 * 7 * 12, dtype=torch.bfloat16).reshape(2, 7, 12)
    first = deterministic_activation_sample(activation, max_rows=5, max_features=4)
    second = deterministic_activation_sample(activation, max_rows=5, max_features=4)

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert first.shape == (5, 4)
    assert first.dtype == torch.float32
    assert first[0].tolist() == [0.0, 4.0, 7.0, 11.0]
    assert first[-1].tolist() == [156.0, 160.0, 163.0, 167.0]


def test_mask_ratio_validation_rejects_invalid_or_empty_values() -> None:
    assert _parse_mask_ratios([1, 0.5, 0]) == (1.0, 0.5, 0.0)
    with pytest.raises(ValueError):
        _parse_mask_ratios([])
    with pytest.raises(ValueError):
        _parse_mask_ratios([1.01])
    with pytest.raises(ValueError):
        _parse_mask_ratios([float("nan")])
