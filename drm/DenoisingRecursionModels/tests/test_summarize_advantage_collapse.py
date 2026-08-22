from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_advantage_collapse import (
    load_metric_rows,
    summarize_advantage_collapse,
)


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_summary_derives_legacy_exact_acr_and_keeps_post_credit_activity(
    tmp_path: Path,
) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(
        path,
        [
            {
                "step": 1,
                "rl/exact_all_wrong_group_fraction": 0.75,
                "rl/exact_all_correct_group_fraction": 0.0,
                "rl/active_group_fraction": 1.0,
            },
            {
                "step": 2,
                "rl/exact_all_wrong_group_fraction": 0.5,
                "rl/exact_all_correct_group_fraction": 0.25,
                "rl/active_group_fraction": 0.875,
            },
        ],
    )

    summary = summarize_advantage_collapse(load_metric_rows(path))

    assert summary["steps"] == 2
    assert summary["exact_advantage_collapse_rate"]["mean"] == pytest.approx(0.75)
    assert summary["shaped_advantage_collapse_rate"]["count"] == 0
    assert summary["post_credit_active_group_fraction"]["mean"] == pytest.approx(
        0.9375
    )
    assert (
        summary["gepo_group_entropy_diagnostic"]["promotion_gate"]["status"]
        == "unavailable"
    )


def test_summary_accepts_matching_direct_and_component_exact_acr(
    tmp_path: Path,
) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(
        path,
        [
            {
                "step": 1,
                "rl/exact_advantage_collapse_rate": 0.625,
                "rl/exact_all_wrong_group_fraction": 0.5,
                "rl/exact_all_correct_group_fraction": 0.125,
                "rl/shaped_advantage_collapse_rate": 0.25,
            }
        ],
    )

    summary = summarize_advantage_collapse(load_metric_rows(path))

    assert summary["exact_advantage_collapse_rate"]["mean"] == pytest.approx(0.625)
    assert summary["shaped_advantage_collapse_rate"]["mean"] == pytest.approx(0.25)


def test_summary_rejects_disagreeing_direct_and_derived_acr(tmp_path: Path) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(
        path,
        [
            {
                "step": 1,
                "rl/exact_advantage_collapse_rate": 0.25,
                "rl/exact_all_wrong_group_fraction": 0.5,
                "rl/exact_all_correct_group_fraction": 0.0,
            }
        ],
    )

    with pytest.raises(ValueError, match="disagree"):
        load_metric_rows(path)


def test_summary_promotes_gepo_only_with_sustained_mixed_group_signal(
    tmp_path: Path,
) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(
        path,
        [
            {
                "step": step,
                "rl/gepo_group_entropy_mean": 0.6,
                "rl/gepo_group_entropy_std": 0.12,
                "rl/gepo_group_entropy_min": 0.3,
                "rl/gepo_group_entropy_max": 0.9,
                "rl/gepo_group_entropy_cv": 0.2,
                "rl/gepo_low_entropy_threshold": 0.576,
                "rl/gepo_high_entropy_threshold": 0.636,
                "rl/gepo_exact_mixed_group_fraction": 0.25,
                "rl/gepo_exact_mixed_entropy_mean": 0.65,
                "rl/gepo_exact_mixed_entropy_std": 0.1,
                "rl/gepo_exact_mixed_eligible_advantage_abs_fraction": 0.3,
                "rl/gepo_low_entropy_group_fraction": 0.25,
                "rl/gepo_high_entropy_group_fraction": 0.25,
                "rl/gepo_eligible_action_fraction": 0.125,
                "rl/gepo_eligible_advantage_abs_fraction": 0.25,
            }
            for step in range(1, 26)
        ],
    )

    summary = summarize_advantage_collapse(load_metric_rows(path))
    diagnostic = summary["gepo_group_entropy_diagnostic"]

    assert diagnostic["series"]["group_entropy_cv"]["median"] == pytest.approx(
        0.2
    )
    assert diagnostic["promotion_gate"]["observed_steps"] == 25
    assert diagnostic["promotion_gate"]["status"] == "promote_matched_ablation"
    assert all(diagnostic["promotion_gate"]["criteria"].values())


def test_summary_promotes_taco_only_with_sustained_positive_tail_mass(
    tmp_path: Path,
) -> None:
    path = tmp_path / "training_metrics.jsonl"
    _write(
        path,
        [
            {
                "step": step,
                "rl/taco_positive_action_fraction": 0.5,
                "rl/taco_risky_selected_action_fraction": 0.02,
                "rl/taco_risky_positive_action_fraction": 0.04,
                "rl/taco_positive_advantage_mass_risky_fraction": 0.03,
                "rl/taco_positive_weight_mean": 0.98,
                "rl/taco_risky_weight_mean": 0.5,
                "rl/taco_minimum_weight": 0.2,
                "rl/taco_positive_sample_probability_mean": 0.4,
                "rl/taco_risky_sample_probability_mean": 0.001,
                "rl/taco_positive_entropy_mean": 0.6,
                "rl/taco_risky_entropy_mean": 0.2,
            }
            for step in range(1, 26)
        ],
    )

    summary = summarize_advantage_collapse(load_metric_rows(path))
    diagnostic = summary["taco_positive_credit_diagnostic"]

    assert diagnostic["series"]["risky_positive_action_fraction"][
        "median"
    ] == pytest.approx(0.04)
    assert diagnostic["promotion_gate"]["observed_steps"] == 25
    assert diagnostic["promotion_gate"]["status"] == "promote_matched_factorial"
    assert all(diagnostic["promotion_gate"]["criteria"].values())
