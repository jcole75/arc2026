from __future__ import annotations

import torch

from scripts.analyze_path_critic_decision_time import (
    binary_auc,
    decision_metrics,
    score_decision_modes,
)


def test_decision_metrics_measure_conditional_sibling_recall() -> None:
    labels = torch.tensor([False, True, True, False, False, False])
    scores = torch.tensor([0.0, 2.0, 1.0, 0.0, 3.0, 2.0])
    report = decision_metrics(scores, labels, group_size=2)

    assert report["exact_auc"] == 0.5625
    assert report["exact_oracle_groups"] == 2
    assert report["exact_top1_hits"] == 2
    assert report["exact_top1_recall"] == 1.0


def test_score_modes_keep_terminal_labels_aligned() -> None:
    labels = torch.tensor([False, True, True, False])
    scores = torch.tensor(
        [
            [2.0, 0.0, 0.0, 2.0],
            [0.0, 2.0, 2.0, 0.0],
        ]
    )
    report = score_decision_modes(scores, labels, group_size=2)

    assert report["boundary_0"]["exact_top1_recall"] == 0.0
    assert report["terminal_boundary"]["exact_top1_recall"] == 1.0
    assert report["pooled_boundary_observations"]["exact_oracle_groups"] == 4
    assert report["mean_path"]["exact_auc"] == 0.5


def test_auc_is_tie_aware_and_rejects_bad_shapes() -> None:
    labels = torch.tensor([True, False, True, False])
    assert binary_auc(torch.ones(4), labels) == 0.5
    try:
        binary_auc(torch.ones(3), labels)
    except ValueError as error:
        assert "matching" in str(error)
    else:
        raise AssertionError("mismatched AUC inputs must fail")
