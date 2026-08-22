from __future__ import annotations

from pathlib import Path

import pytest
from scripts.analyze_drm_three_path_uncertainty import (
    summarize_three_path_selection,
    task_cluster_bootstrap_interval,
)
import torch
from train_drm_rl import rollout_uncertainty_entropy


def _summarize(
    exact: torch.Tensor,
    uncertainty: torch.Tensor,
    behavior: torch.Tensor | None = None,
) -> dict[str, object]:
    if behavior is None:
        behavior = -uncertainty
    return summarize_three_path_selection(
        exact,
        exact.to(torch.float32),
        uncertainty,
        behavior,
        torch.arange(exact.shape[0]),
        minimum_global_exact_gain=0.02,
        minimum_mixed_exact_gain=0.10,
        minimum_mixed_groups=2,
        minimum_exact_auc=0.55,
        minimum_held_out_tasks=2,
        bootstrap_samples=500,
        bootstrap_confidence=0.90,
        bootstrap_seed=123,
    )


def test_lowest_uncertainty_captures_oracle_paths_and_passes_gate() -> None:
    exact = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
            [0, 0, 0],
        ],
        dtype=torch.float32,
    )
    uncertainty = torch.tensor(
        [
            [0.1, 0.8, 0.9],
            [0.8, 0.1, 0.9],
            [0.8, 0.9, 0.1],
            [0.1, 0.2, 0.3],
            [0.7, 0.8, 0.9],
        ]
    )
    summary = _summarize(exact, uncertainty)
    assert summary["random_path_expected_exact"] == pytest.approx(0.4)
    assert summary["lowest_uncertainty_exact"] == pytest.approx(0.8)
    assert summary["oracle_three_exact"] == pytest.approx(0.8)
    assert summary["mixed_groups"] == 3
    assert summary["gate_passed"] is True


def test_gate_fails_when_uncertainty_does_not_rank_correct_paths() -> None:
    exact = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)
    uncertainty = torch.tensor([[0.9, 0.1, 0.2], [0.1, 0.9, 0.2], [0.1, 0.2, 0.9]])
    summary = _summarize(exact, uncertainty)
    assert summary["lowest_uncertainty_exact"] == 0.0
    assert summary["gate_passed"] is False
    assert summary["gate_checks"]["global_exact_gain"] is False


def test_likelihood_baseline_is_reported_independently() -> None:
    exact = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.float32)
    uncertainty = torch.tensor([[0.1, 0.2, 0.3], [0.2, 0.1, 0.3]])
    behavior = torch.tensor([[0.0, 2.0, 1.0], [2.0, 0.0, 1.0]])
    summary = _summarize(exact, uncertainty, behavior)
    assert summary["lowest_uncertainty_exact"] == 1.0
    assert summary["highest_likelihood_exact"] == 0.0


def test_rejects_non_three_path_input() -> None:
    values = torch.zeros((2, 4))
    with pytest.raises(ValueError, match="groups of three"):
        _summarize(values, values)


def test_launcher_is_serialized_and_support_only() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "run_local_w2048_three_path_uncertainty.sh").read_text(encoding="utf-8")
    assert "GROUP_LEAVEOUT_QUALITY_COMPLETE" in launcher
    assert "while nvidia-smi" in launcher
    assert "--prompts 96" in launcher
    assert "--group-size 3" in launcher
    assert "--minimum-exact-auc 0.55" in launcher
    assert "--bootstrap-samples 2000" in launcher
    assert "WANDB_MODE=disabled" in launcher
    assert "/media/jcole75/8T" in launcher


def test_summary_schema_declares_label_isolation(tmp_path: Path) -> None:
    # Schema literals are part of the executable provenance contract.
    source = (Path(__file__).resolve().parents[1] / "scripts" / "analyze_drm_three_path_uncertainty.py").read_text(
        encoding="utf-8"
    )
    assert '"query_labels_loaded": False' in source
    assert '"selection_uses_labels": False' in source
    assert '"model_updates": 0' in source


def test_task_cluster_bootstrap_weights_tasks_not_repeated_views() -> None:
    interval = task_cluster_bootstrap_interval(
        torch.tensor([1.0, 1.0, 1.0, -1.0]),
        torch.tensor([10, 10, 10, 20]),
        samples=1000,
        confidence=0.90,
        seed=7,
    )
    assert interval is not None
    assert interval["task_count"] == 2
    assert interval["task_balanced_mean"] == pytest.approx(0.0)


def test_cluster_bootstrap_requires_multiple_tasks() -> None:
    assert (
        task_cluster_bootstrap_interval(
            torch.tensor([0.1, 0.2]),
            torch.tensor([1, 1]),
            samples=10,
            confidence=0.90,
            seed=1,
        )
        is None
    )


def test_uncertainty_temperature_is_independent_of_sampling_temperature() -> None:
    logits = torch.tensor([[[4.0, 1.0, 0.0, -2.0], [2.0, 2.0, 0.0, -2.0]]])
    sharp = rollout_uncertainty_entropy(
        logits,
        mask_token_id=3,
        temperature=0.05,
    )
    calibrated = rollout_uncertainty_entropy(
        logits,
        mask_token_id=3,
        temperature=1.0,
    )
    assert sharp.shape == (1,)
    assert torch.isfinite(sharp).all()
    assert float(calibrated) > float(sharp)


def test_launcher_uses_calibrated_entropy_temperature() -> None:
    launcher = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_local_w2048_three_path_uncertainty.sh"
    ).read_text(encoding="utf-8")
    assert "--token-temperature 0.05" in launcher
    assert "--uncertainty-temperature 1.0" in launcher
