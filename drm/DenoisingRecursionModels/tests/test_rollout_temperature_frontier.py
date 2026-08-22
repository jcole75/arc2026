from __future__ import annotations

import pytest
import torch

from scripts.analyze_drm_rollout_temperature_frontier import (
    _parse_group_quotas,
    _parse_batch_sizes,
    select_throughput_batch,
    prompt_batch_fingerprint,
    _parse_arm,
    _parse_schedule_arm,
    interleave_temperature_chunks,
    select_temperature_arm,
    summarize_temperature_arm,
)


def test_temperature_summary_separates_mixed_quality_and_diversity() -> None:
    predictions = torch.tensor(
        [
            [2, 3],
            [2, 3],
            [2, 4],
            [4, 4],
            [5, 5],
            [5, 6],
            [6, 5],
            [6, 6],
        ]
    )
    exact = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
    components = {
        "exact": exact,
        "cell_accuracy": torch.tensor(
            [1.0, 1.0, 0.5, 0.0, 0.5, 0.5, 0.5, 0.5]
        ),
        "dimensions": torch.ones(8),
        "invalid_fraction": torch.zeros(8),
    }
    rewards = 2 * exact + components["cell_accuracy"]

    summary = summarize_temperature_arm(
        predictions,
        components,
        rewards,
        torch.arange(8, dtype=torch.float32),
        -torch.arange(8, dtype=torch.float32),
        group_size=4,
    )

    assert summary["groups"] == 2
    assert summary["trajectory_exact"] == pytest.approx(0.25)
    assert summary["oracle_group_exact"] == pytest.approx(0.5)
    assert summary["exact_mixed_group_fraction"] == pytest.approx(0.5)
    assert summary["exact_all_wrong_group_fraction"] == pytest.approx(0.5)
    assert summary["exact_all_correct_group_fraction"] == 0
    assert summary["mean_unique_completions_per_group"] == pytest.approx(3.5)
    assert summary["fully_unique_group_fraction"] == pytest.approx(0.5)


def _row(
    name: str,
    token_temperature: float,
    position_temperature: float,
    *,
    exact: float,
    cell: float,
    mixed: float,
    oracle: float,
    reward_std: float,
) -> dict[str, object]:
    return {
        "name": name,
        "token_temperature": token_temperature,
        "position_temperature": position_temperature,
        "metrics": {
            "trajectory_exact": exact,
            "mean_cell_accuracy": cell,
            "exact_mixed_group_fraction": mixed,
            "oracle_group_exact": oracle,
            "mean_group_reward_std": reward_std,
        },
    }


def test_temperature_selection_prefers_mixed_groups_with_quality_guards() -> None:
    rows = [
        _row(
            "baseline",
            0.9,
            0.5,
            exact=0.60,
            cell=0.95,
            mixed=0.40,
            oracle=0.80,
            reward_std=0.5,
        ),
        _row(
            "useful_stochastic",
            1.2,
            1.0,
            exact=0.59,
            cell=0.947,
            mixed=0.55,
            oracle=0.85,
            reward_std=0.6,
        ),
        _row(
            "too_noisy",
            1.5,
            1.5,
            exact=0.50,
            cell=0.90,
            mixed=0.70,
            oracle=0.90,
            reward_std=0.8,
        ),
    ]

    selected = select_temperature_arm(
        rows,
        baseline_name="baseline",
        maximum_exact_regression=0.02,
        maximum_cell_regression=0.005,
    )

    assert selected["name"] == "useful_stochastic"
    assert rows[1]["quality_guard_passed"] is True
    assert rows[2]["quality_guard_passed"] is False


@pytest.mark.parametrize(
    "value",
    ("missing", "name:0:1", "name:nan:1", "name:1:-2", ":1:1"),
)
def test_temperature_arm_parser_rejects_invalid_values(value: str) -> None:
    with pytest.raises(Exception):
        _parse_arm(value)


def test_temperature_arm_parser_accepts_optional_odd_alpha() -> None:
    assert _parse_arm("baseline:0.9:0.5") == (
        "baseline", 0.9, 0.5, 0.0, "vocab_max", 2.0
    )
    assert _parse_arm("odd16:0.9:0.5:16") == (
        "odd16", 0.9, 0.5, 16.0, "vocab_max", 2.0
    )
    assert _parse_arm("spatial:0.9:0.5:16:spatial_flat") == (
        "spatial", 0.9, 0.5, 16.0, "spatial_flat", 2.0
    )
    assert _parse_arm("skew1:0.9:0.5:0:vocab_max:1") == (
        "skew1", 0.9, 0.5, 0.0, "vocab_max", 1.0
    )


def test_schedule_arm_parser_broadcasts_position_temperature() -> None:
    assert _parse_schedule_arm("mdp:0.1,0.4,0.7,1.0:0.5") == (
        "mdp",
        (0.1, 0.4, 0.7, 1.0),
        (0.5, 0.5, 0.5, 0.5),
    )
    with pytest.raises(Exception):
        _parse_schedule_arm("bad:0.1,0.4:0.5,0.7,1.0")
    with pytest.raises(Exception):
        _parse_schedule_arm("bad:0.1,nan:0.5")


def test_temperature_chunks_are_interleaved_prompt_major() -> None:
    low = torch.tensor([[10], [11], [20], [21]])
    high = torch.tensor([[12], [13], [22], [23]])
    combined = interleave_temperature_chunks([low, high], prompts=2)
    assert combined.tolist() == [[10], [11], [12], [13], [20], [21], [22], [23]]

    with pytest.raises(ValueError):
        interleave_temperature_chunks([low, torch.tensor([[1], [2], [3]])], prompts=2)


def test_prompt_group_quotas_are_exact_and_validated() -> None:
    assert _parse_group_quotas("arc15=47,arc2=47") == {
        "arc15": 47,
        "arc2": 47,
    }
    with pytest.raises(ValueError):
        _parse_group_quotas("arc15=2,arc15=3")


def test_throughput_batch_selection_uses_worst_arm_rate() -> None:
    rows = [
        {
            "status": "complete",
            "prompt_batch_size": 4,
            "baseline_trajectories_per_second": 10.0,
            "odd_trajectories_per_second": 9.0,
        },
        {
            "status": "complete",
            "prompt_batch_size": 8,
            "baseline_trajectories_per_second": 14.0,
            "odd_trajectories_per_second": 8.0,
        },
        {"status": "oom", "prompt_batch_size": 16},
    ]
    assert _parse_batch_sizes("4,8,16") == [4, 8, 16]
    assert select_throughput_batch(rows) == 4


def test_prompt_fingerprint_binds_exact_examples() -> None:
    batch = {
        "puzzle_identifiers": torch.tensor([3, 7]),
        "inputs": torch.tensor([[2, 3], [4, 5]]),
        "labels": torch.tensor([[3, 4], [5, 6]]),
    }
    baseline = prompt_batch_fingerprint(batch)
    assert prompt_batch_fingerprint({key: value.clone() for key, value in batch.items()}) == baseline
    changed = {key: value.clone() for key, value in batch.items()}
    changed["inputs"][1, 1] = 9
    assert prompt_batch_fingerprint(changed) != baseline
