import pytest
import torch

from scripts.analyze_rma_support_causal_consistency import gap_statistics


def test_gap_statistics_aggregates_examples_by_task() -> None:
    correct = {
        "puzzle_identifiers": torch.tensor([1, 1, 2, 0]),
        "per_example_lm_loss": torch.tensor([1.0, 2.0, 3.0, 0.0]),
    }
    intervention = {
        "puzzle_identifiers": torch.tensor([1, 1, 2, 0]),
        "per_example_lm_loss": torch.tensor([2.0, 1.0, 5.0, 9.0]),
    }

    result = gap_statistics(correct, intervention)

    assert result["examples"] == 3
    assert result["identifier_variants"] == 2
    assert result["task_gaps"] == pytest.approx([0.0, 2.0])
    assert result["task_positive_fraction"] == 0.5
    assert result["task_q25_gap"] == pytest.approx(0.5)


def test_gap_statistics_requires_identical_pair_order() -> None:
    correct = {
        "puzzle_identifiers": torch.tensor([1, 2]),
        "per_example_lm_loss": torch.tensor([1.0, 1.0]),
    }
    intervention = {
        "puzzle_identifiers": torch.tensor([2, 1]),
        "per_example_lm_loss": torch.tensor([2.0, 2.0]),
    }

    with pytest.raises(ValueError, match="identifier order"):
        gap_statistics(correct, intervention)
