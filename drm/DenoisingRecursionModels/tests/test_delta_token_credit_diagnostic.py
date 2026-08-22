from pathlib import Path

import pytest
import torch

from scripts.diagnose_delta_token_credit import summarize_delta_actions


def test_delta_diagnostic_summary_separates_action_categories() -> None:
    weights = torch.tensor([[1.2, 0.8, 1.1, 0.9]])
    probabilities = torch.tensor([[0.8, 0.2, 0.7, 0.3]])
    entropies = torch.tensor([[0.2, 0.8, 0.3, 0.7]])
    tokens = torch.tensor([[2, 4, 1, 9]])
    labels = torch.tensor([[2, 3, 1, -100]])
    advantages = torch.ones_like(weights)

    summary = summarize_delta_actions(
        weights,
        probabilities,
        entropies,
        tokens,
        labels,
        advantages,
        degenerate_batches=0,
        total_batches=1,
    )

    assert summary["action_count"] == 4
    assert summary["target_valid_action_count"] == 3
    assert summary["padding_action_count"] == 1
    assert summary["correct_target_action_count"] == 2
    assert summary["coefficient_mean"] == pytest.approx(1.0)
    assert summary["coefficient_mean_correct_target"] > summary[
        "coefficient_mean_incorrect_target"
    ]
    assert summary["nondegenerate_batch_fraction"] == 1.0
    assert summary["recommend_matched_training_arm"] is True


def test_delta_diagnostic_summary_rejects_misaligned_tensors() -> None:
    with pytest.raises(ValueError, match="do not align"):
        summarize_delta_actions(
            torch.ones(1, 2),
            torch.ones(1, 3),
            torch.ones(1, 2),
            torch.ones(1, 2, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.long),
            torch.ones(1, 2),
            degenerate_batches=0,
            total_batches=1,
        )


def test_delta_diagnostic_is_support_only_zero_update_and_boundary_matched() -> None:
    source = (
        Path(__file__).parents[1] / "scripts" / "diagnose_delta_token_credit.py"
    ).read_text(encoding="utf-8")
    assert 'Path(args.data_path) / "train" / "dataset.json"' in source
    assert 'Path(args.data_path) / "test"' not in source
    assert '"query_labels_loaded": False' in source
    assert '"optimizer_updates": 0' in source
    assert "record_delta_context=True" in source
    assert "gradient_boundaries=1" in source
    assert 'gradient_boundary_selection="uniform"' in source
    assert '"coefficient_construction_uses_terminal_cell_labels": False' in source
