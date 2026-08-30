import pytest
import torch

from scripts.analyze_rma_support_effect_concentration import (
    arm_similarity,
    base_family_statistics,
    feature_correlations,
)


def test_base_family_statistics_groups_augmented_identifiers() -> None:
    correct = {
        "puzzle_identifiers": torch.tensor([1, 2, 3, 0]),
        "per_example_lm_loss": torch.tensor([1.0, 2.0, 1.0, 0.0]),
    }
    intervention = {
        "puzzle_identifiers": torch.tensor([1, 2, 3, 0]),
        "per_example_lm_loss": torch.tensor([2.0, 3.0, 0.0, 9.0]),
    }

    result = base_family_statistics(correct, intervention, {1: "a", 2: "a", 3: "b"})

    assert result["base_families"] == 2
    assert result["ordered_base_family_gaps"] == [
        {"task": "a", "mean_gap": 1.0},
        {"task": "b", "mean_gap": -1.0},
    ]
    assert result["positive_fraction"] == 0.5
    assert result["top1_positive_mass_share"] == 1.0


def test_arm_similarity_reports_rank_and_top_overlap() -> None:
    first = {"ordered_base_family_gaps": [
        {"task": "a", "mean_gap": 3.0}, {"task": "b", "mean_gap": 2.0},
        {"task": "c", "mean_gap": 1.0}, {"task": "d", "mean_gap": 0.0},
    ]}
    second = {"ordered_base_family_gaps": [
        {"task": "a", "mean_gap": 4.0}, {"task": "b", "mean_gap": 3.0},
        {"task": "d", "mean_gap": 2.0}, {"task": "c", "mean_gap": 1.0},
    ]}

    result = arm_similarity(first, second)

    assert result["pearson"] == pytest.approx(0.8)
    assert result["spearman"] > 0.7
    assert result["top3_overlap"] == pytest.approx(2 / 3)


def test_feature_correlations_detect_area_relationship() -> None:
    statistics = {"ordered_base_family_gaps": [
        {"task": "a", "mean_gap": 1.0},
        {"task": "b", "mean_gap": 2.0},
        {"task": "c", "mean_gap": 3.0},
    ]}
    features = {
        "a": {"area": 1.0}, "b": {"area": 2.0}, "c": {"area": 3.0}
    }

    result = feature_correlations(statistics, features)

    assert result["area"]["pearson"] == pytest.approx(1.0)
    assert result["area"]["spearman"] == pytest.approx(1.0)
