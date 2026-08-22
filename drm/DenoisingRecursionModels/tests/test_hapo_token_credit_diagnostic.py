from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.diagnose_hapo_token_credit import (
    collect_hapo_boundary_actions,
    summarize_hapo_actions,
)


def test_hapo_collects_actions_across_ordered_denoising_boundaries() -> None:
    labels = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]])
    records = [
        SimpleNamespace(
            step_index=1,
            keep_count=2,
            delta_token_entropy=torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
            tokens=torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]]),
            position_order=torch.tensor([[3, 1, 0, 2], [2, 0, 1, 3]]),
        ),
        SimpleNamespace(
            step_index=15,
            keep_count=4,
            delta_token_entropy=torch.tensor(
                [[1.0, 1.1, 1.2, 1.3], [2.0, 2.1, 2.2, 2.3]]
            ),
            tokens=torch.tensor([[12, 13, 14, 15], [16, 17, 18, 19]]),
            position_order=torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]]),
        ),
    ]

    entropies, tokens, selected_labels, indices, counts = (
        collect_hapo_boundary_actions(records, labels)
    )

    assert entropies.shape == tokens.shape == selected_labels.shape == (2, 6)
    assert indices == [1, 15]
    assert counts == [2, 4]
    assert tokens[0].tolist() == [5, 3, 12, 13, 14, 15]
    assert selected_labels[1].tolist() == [22, 20, 23, 22, 21, 20]


def test_hapo_rejects_duplicate_or_unordered_boundaries() -> None:
    labels = torch.zeros(1, 2, dtype=torch.long)
    record = SimpleNamespace(
        step_index=2,
        keep_count=1,
        delta_token_entropy=torch.ones(1, 1),
        tokens=torch.ones(1, 2, dtype=torch.long),
        position_order=torch.tensor([[0, 1]]),
    )
    with pytest.raises(ValueError, match="unique and ordered"):
        collect_hapo_boundary_actions([record, record], labels)


def test_hapo_diagnostic_promotes_nontrivial_error_aligned_credit() -> None:
    base = torch.tensor([[1.0] * 4, [-1.0] * 4])
    shaped = torch.tensor([[1.1, 0.9, 1.1, 0.9], [-1.1, -0.9, -1.1, -0.9]])
    entropies = torch.tensor([[0.8, 0.2, 0.8, 0.2], [0.8, 0.2, 0.8, 0.2]])
    labels = torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5]])
    tokens = torch.tensor([[9, 3, 9, 5], [9, 3, 9, 5]])

    summary = summarize_hapo_actions(
        shaped,
        base,
        entropies,
        tokens,
        labels,
        degenerate_groups=0,
        total_groups=2,
    )

    assert summary["positive_advantage_trajectory_count"] == 1
    assert summary["negative_advantage_trajectory_count"] == 1
    assert summary["sign_violation_count"] == 0
    assert summary["magnitude_ratio_p90_minus_p10"] == pytest.approx(0.2)
    assert summary["terminal_error_rate_amplified"] == pytest.approx(1.0)
    assert summary["terminal_error_rate_damped"] == pytest.approx(0.0)
    assert summary["recommend_matched_training_arm"] is True


def test_hapo_diagnostic_rejects_misaligned_tensors() -> None:
    with pytest.raises(ValueError, match="do not align"):
        summarize_hapo_actions(
            torch.ones(1, 2),
            torch.ones(1, 3),
            torch.ones(1, 2),
            torch.ones(1, 2, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.long),
            degenerate_groups=0,
            total_groups=1,
        )


def test_hapo_diagnostic_is_support_only_zero_update_and_label_separated() -> None:
    source = (
        Path(__file__).parents[1] / "scripts" / "diagnose_hapo_token_credit.py"
    ).read_text(encoding="utf-8")
    assert 'Path(args.data_path) / "train" / "dataset.json"' in source
    assert 'Path(args.data_path) / "test"' not in source
    assert '"query_labels_loaded": False' in source
    assert '"optimizer_updates": 0' in source
    assert "record_delta_context=True" in source
    assert "gradient_boundaries=args.gradient_boundaries" in source
    assert 'parser.add_argument("--gradient-boundaries", type=int, default=4)' in source
    assert 'gradient_boundary_selection="uniform"' in source
    assert '"coefficient_construction_uses_terminal_cell_labels": False' in source
    assert '"support_labels_used_only_posthoc": True' in source
