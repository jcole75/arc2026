from __future__ import annotations

import pytest
import torch
from torch import nn

from models.layers import CastedLinear
from scripts.analyze_drm_parameter_noise_frontier import (
    _parse_arm,
    select_parameter_noise_arm,
    summarize_cached_parameter_noise,
)


class _NoiseModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = nn.Module()
        self.core.recurrent_block = nn.Module()
        self.core.recurrent_block.layers = nn.ModuleList(
            [CastedLinear(4, 4, bias=False), CastedLinear(4, 4, bias=False)]
        )
        self.head = CastedLinear(4, 3, bias=False)


def _row(
    name: str,
    relative_std: float,
    *,
    exact: float,
    cell: float,
    mixed: float,
    oracle: float,
    unique: float,
    reward_std: float,
) -> dict[str, object]:
    return {
        "name": name,
        "relative_std": relative_std,
        "noise_scope": "all",
        "metrics": {
            "trajectory_exact": exact,
            "mean_cell_accuracy": cell,
            "exact_mixed_group_fraction": mixed,
            "oracle_group_exact": oracle,
            "mean_unique_completions_per_group": unique,
            "mean_group_reward_std": reward_std,
        },
    }


def test_parameter_noise_selection_prefers_guarded_mixed_groups() -> None:
    rows = [
        _row(
            "clean",
            0.0,
            exact=0.10,
            cell=0.90,
            mixed=0.25,
            oracle=0.30,
            unique=3.0,
            reward_std=0.20,
        ),
        _row(
            "useful",
            0.001,
            exact=0.09,
            cell=0.898,
            mixed=0.40,
            oracle=0.42,
            unique=3.7,
            reward_std=0.28,
        ),
        _row(
            "too_noisy",
            0.003,
            exact=0.06,
            cell=0.88,
            mixed=0.50,
            oracle=0.50,
            unique=4.0,
            reward_std=0.35,
        ),
    ]

    selected = select_parameter_noise_arm(
        rows,
        baseline_name="clean",
        maximum_exact_regression=0.02,
        maximum_cell_regression=0.005,
    )

    assert selected["name"] == "useful"
    assert selected["noise_scope"] == "all"
    assert rows[1]["quality_guard_passed"] is True
    assert rows[2]["quality_guard_passed"] is False


def test_parameter_noise_selection_uses_smallest_scale_as_final_tie_break() -> None:
    common = dict(
        exact=0.10,
        cell=0.90,
        mixed=0.30,
        oracle=0.35,
        unique=3.2,
        reward_std=0.25,
    )
    rows = [
        _row("clean", 0.0, **common),
        _row("larger", 0.003, **common),
    ]

    selected = select_parameter_noise_arm(
        rows,
        baseline_name="clean",
        maximum_exact_regression=0.02,
        maximum_cell_regression=0.005,
    )

    assert selected["name"] == "clean"


def test_cached_parameter_noise_summary_excludes_nonrecurrent_head() -> None:
    torch.manual_seed(5)
    model = _NoiseModel()
    for index, layer in enumerate(model.core.recurrent_block.layers):
        layer.set_training_weight_noise(relative_std=0.01, seed=10 + index)
    model.head.set_training_weight_noise(relative_std=0.5, seed=99)

    summary = summarize_cached_parameter_noise(model)

    assert summary["tensor_count"] == 2
    assert summary["parameter_count"] == 32
    assert summary["realized_relative_rms"] == pytest.approx(0.01, rel=0.35)


@pytest.mark.parametrize(
    "value",
    ("missing", "name:-1", "name:nan", "name:inf", ":0.1", "a:1:bad", "a:1:mlp:x"),
)
def test_parameter_noise_arm_parser_rejects_invalid_values(value: str) -> None:
    with pytest.raises(Exception):
        _parse_arm(value)


def test_parameter_noise_arm_parser_accepts_zero() -> None:
    assert _parse_arm("clean:0") == ("clean", 0.0, "all")
    assert _parse_arm("mlp:0.001:mlp") == ("mlp", 0.001, "mlp")
