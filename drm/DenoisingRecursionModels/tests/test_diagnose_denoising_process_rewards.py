from __future__ import annotations

import pytest
from scripts.diagnose_denoising_process_rewards import (
    parse_prompt_group_quotas,
    select_prompt_rows,
    summarize_denoising_process_rewards,
    summarize_process_rewards_by_boundary,
)
import torch


def test_prompt_group_quota_parser_and_row_selection_are_exact() -> None:
    quotas = parse_prompt_group_quotas("arc15_hard100=2,arc2_full120=1")
    remaining = dict(quotas)
    counts: dict[int, int] = {}
    selected = select_prompt_rows(
        torch.tensor([11, 22, 12, 23]),
        identifier_groups={
            11: "arc15_hard100",
            12: "arc15_hard100",
            22: "arc2_full120",
            23: "arc2_full120",
        },
        remaining_quotas=remaining,
        remaining_total=3,
        selected_identifier_counts=counts,
        max_prompts_per_task=1,
    )
    assert selected.tolist() == [0, 1, 2]
    assert remaining == {"arc15_hard100": 0, "arc2_full120": 0}
    assert counts == {11: 1, 22: 1, 12: 1}


def test_prompt_row_selection_skips_duplicate_tasks() -> None:
    remaining = {"arc15_hard100": 2, "arc2_full120": 1}
    counts = {11: 1}
    selected = select_prompt_rows(
        torch.tensor([11, 12, 22]),
        identifier_groups={
            11: "arc15_hard100",
            12: "arc15_hard100",
            22: "arc2_full120",
        },
        remaining_quotas=remaining,
        remaining_total=2,
        selected_identifier_counts=counts,
        max_prompts_per_task=1,
    )
    assert selected.tolist() == [1, 2]
    assert counts == {11: 1, 12: 1, 22: 1}


@pytest.mark.parametrize(
    "specification",
    ["arc15_hard100", "arc15_hard100=0", "arc15_hard100=1,arc15_hard100=2"],
)
def test_prompt_group_quota_parser_rejects_invalid_specs(specification: str) -> None:
    with pytest.raises(ValueError):
        parse_prompt_group_quotas(specification)


def test_dpr_summary_uses_group_baseline_and_positive_outcome_gate() -> None:
    base_exact = torch.tensor(
        [
            [True, False],
            [True, False],
            [False, False],
            [False, False],
        ]
    )
    suffix_exact = torch.tensor(
        [
            [[True, True], [False, False]],
            [[True, False], [False, False]],
            [[True, False], [False, False]],
            [[False, False], [False, False]],
        ]
    )

    summary, tensors = summarize_denoising_process_rewards(
        base_exact,
        suffix_exact,
        augmentation_views=2,
    )

    torch.testing.assert_close(
        tensors["baseline_success"].flatten(),
        torch.tensor([0.5, 0.5, 0.0, 0.0]),
    )
    torch.testing.assert_close(
        tensors["process_reward"],
        torch.tensor(
            [
                [0.5, -0.5],
                [0.0, -0.5],
                [0.5, 0.0],
                [0.0, 0.0],
            ]
        ),
    )
    # Only the correct member of each mixed full-rollout group receives DPR.
    torch.testing.assert_close(
        tensors["gated_process_reward"],
        torch.tensor(
            [
                [0.5, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ]
        ),
    )
    assert summary["base_mixed_group_fraction"] == pytest.approx(0.5)
    assert summary["positive_outcome_count"] == 2
    assert summary["process_reward_min"] == pytest.approx(-0.5)
    assert summary["process_reward_max"] == pytest.approx(0.5)


def test_dpr_summary_rejects_misaligned_views() -> None:
    with pytest.raises(ValueError, match="divisible"):
        summarize_denoising_process_rewards(
            torch.zeros(3, 2, dtype=torch.bool),
            torch.zeros(3, 2, 2, dtype=torch.bool),
            augmentation_views=2,
        )


def test_dpr_boundary_summary_aligns_random_cached_steps() -> None:
    selected = torch.tensor([1, 2, 1, 2])
    tensors = {
        "process_success": torch.tensor([[1.0, 0.0], [0.5, 0.0]]),
        "process_reward": torch.tensor([[0.5, -0.5], [0.5, 0.0]]),
        "outcome_advantage": torch.tensor([[0.5, -0.5], [0.0, 0.0]]),
    }

    rows = summarize_process_rewards_by_boundary(selected, tensors)

    assert rows["1"] == {
        "rollout_count": 2,
        "process_success_mean": pytest.approx(0.75),
        "process_reward_mean": pytest.approx(0.5),
        "process_reward_std": pytest.approx(0.0),
        "process_reward_positive_fraction": pytest.approx(1.0),
        "positive_outcome_count": 1,
        "positive_outcome_process_reward_mean": pytest.approx(0.5),
    }
    assert rows["2"]["rollout_count"] == 2
    assert rows["2"]["process_reward_mean"] == pytest.approx(-0.25)


def test_dpr_boundary_summary_rejects_misaligned_rows() -> None:
    with pytest.raises(ValueError, match="do not align"):
        summarize_process_rewards_by_boundary(
            torch.tensor([1, 2, 3]),
            {
                "process_success": torch.zeros(2),
                "process_reward": torch.zeros(2),
                "outcome_advantage": torch.zeros(2),
            },
        )
