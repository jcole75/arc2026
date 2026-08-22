from __future__ import annotations

import pytest
import torch

from scripts.diagnose_vgrpo_variance import (
    _average_ranks,
    summarize_vgrpo_diagnostic,
    summarize_vgrpo_strategy,
)


def test_average_ranks_preserves_ties() -> None:
    ranks = _average_ranks(torch.tensor([3.0, 1.0, 1.0, 2.0]))
    torch.testing.assert_close(ranks, torch.tensor([3.0, 0.5, 0.5, 2.0], dtype=torch.float64))


def test_vgrpo_strategy_summary_reports_repeat_variance_and_rank() -> None:
    estimates = torch.tensor(
        [
            [-4.0, -3.0, -2.0, -1.0],
            [-4.2, -2.9, -2.1, -0.8],
            [-3.8, -3.1, -1.9, -1.2],
        ]
    )
    row = summarize_vgrpo_strategy(
        estimates,
        torch.tensor([1.0, 1.2, 0.8]),
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
        group_size=4,
        replay_error_abs_max=0.0,
    )
    assert row["candidate_count"] == 4
    assert row["repeat_count"] == 3
    assert float(row["candidate_estimator_cv_mean"]) > 0
    assert float(row["gradient_norm_cv"]) > 0
    assert row["reward_rank_correlation_mean"] == pytest.approx(0.8944271909999159)


def test_vgrpo_diagnostic_promotes_only_matched_lower_variance_treatment() -> None:
    rewards = torch.tensor([0.0, 0.0, 1.0, 1.0])
    baseline = torch.tensor(
        [
            [-5.0, -4.0, -2.0, -1.0],
            [-4.0, -5.0, -1.0, -2.0],
            [-6.0, -3.0, -3.0, 0.0],
        ]
    )
    treatment = torch.tensor(
        [
            [-5.0, -4.0, -2.0, -1.0],
            [-5.05, -3.95, -2.05, -0.95],
            [-4.95, -4.05, -1.95, -1.05],
        ]
    )
    payload = summarize_vgrpo_diagnostic(
        {
            "independent_uniform": {
                "estimates": baseline,
                "gradient_norms": torch.tensor([0.5, 1.5, 1.0]),
                "rewards": rewards,
                "replay_error_abs_max": 0.0,
            },
            "group_shared_uniform": {
                "estimates": baseline,
                "gradient_norms": torch.tensor([0.5, 1.5, 1.0]),
                "rewards": rewards,
                "replay_error_abs_max": 0.0,
            },
            "group_shared_stratified": {
                "estimates": treatment,
                "gradient_norms": torch.tensor([0.98, 1.0, 1.02]),
                "rewards": rewards,
                "replay_error_abs_max": 0.0,
            },
        },
        group_size=4,
    )
    assert payload["recommend_training_arm"] is True


def test_vgrpo_strategy_summary_rejects_incomplete_groups() -> None:
    with pytest.raises(ValueError, match="complete sibling"):
        summarize_vgrpo_strategy(
            torch.ones(2, 3),
            torch.ones(2),
            torch.ones(3),
            group_size=2,
            replay_error_abs_max=0.0,
        )
