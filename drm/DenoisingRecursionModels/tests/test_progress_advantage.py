from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.analyze_drm_progress_advantage import summarize_progress_advantage


def _summary(
    exact: torch.Tensor,
    progress: torch.Tensor,
    behavior: torch.Tensor,
    entropy: torch.Tensor,
) -> dict[str, object]:
    return summarize_progress_advantage(
        exact,
        exact.to(torch.float32),
        progress,
        behavior,
        entropy,
        torch.arange(exact.shape[0]),
        minimum_exact_auc=0.55,
        minimum_exact_gain=0.02,
        minimum_mixed_groups=2,
        minimum_held_out_tasks=2,
        bootstrap_samples=500,
        bootstrap_confidence=0.90,
        bootstrap_seed=123,
    )


def test_progress_mean_selects_correct_paths_and_beats_causal_controls() -> None:
    exact = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0],
        ],
        dtype=torch.float32,
    )
    progress = torch.tensor(
        [
            [[3, 1, 0], [0, 3, 1], [1, 0, 3], [3, 0, 1]],
            [[4, 0, 1], [1, 4, 0], [0, 1, 4], [4, 1, 0]],
        ],
        dtype=torch.float32,
    )
    # Both causal controls deliberately prefer an incorrect path.
    behavior = torch.tensor(
        [
            [[0, 4, 1], [4, 0, 1], [4, 1, 0], [0, 4, 1]],
            [[0, 3, 1], [3, 0, 1], [3, 1, 0], [0, 3, 1]],
        ],
        dtype=torch.float32,
    )
    entropy = torch.tensor(
        [
            [[3, 0, 2], [0, 3, 2], [0, 2, 3], [3, 0, 2]],
            [[4, 0, 2], [0, 4, 2], [0, 2, 4], [4, 0, 2]],
        ],
        dtype=torch.float32,
    )

    summary = _summary(exact, progress, behavior, entropy)

    assert summary["selectors"]["progress_mean"]["selected_exact"] == 1.0
    assert summary["selectors"]["behavior_likelihood"]["selected_exact"] == 0.0
    assert summary["selectors"]["negative_entropy"]["selected_exact"] == 0.0
    assert summary["gate_passed"] is True


def test_progress_gate_rejects_nonpredictive_reference_delta() -> None:
    exact = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.float32)
    flat = torch.zeros((2, 2, 3), dtype=torch.float32)

    summary = _summary(exact, flat, flat, flat)

    assert summary["gate_passed"] is False
    assert summary["gate_checks"]["exact_auc"] is False


def test_progress_summary_rejects_misaligned_boundary_scores() -> None:
    exact = torch.zeros((2, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="boundaries,prompts,group"):
        _summary(
            exact,
            torch.zeros((2, 3)),
            torch.zeros((2, 2, 3)),
            torch.zeros((2, 2, 3)),
        )


def test_progress_diagnostic_is_support_only_and_replays_every_boundary() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "analyze_drm_progress_advantage.py"
    ).read_text(encoding="utf-8")
    assert 'create_dataloader(\n        behavior_config,\n        "train"' in source
    assert "test_set_mode=False" in source
    assert 'gradient_boundary_selection="random_uniform_all"' in source
    assert "base = _base_model(wrapped_model)" in source
    assert "_base_model(behavior_state.model).get_drm_inference_timesteps()" in source
    assert "behavior_scores - reference_scores" in source
    assert '"query_labels_loaded": False' in source
    assert '"selection_uses_labels": False' in source
    assert '"model_updates": 0' in source


def test_progress_launcher_binds_the_known_adamw_promotion_pair() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_local_w2048_progress_advantage.sh"
    ).read_text(encoding="utf-8")
    assert "drm_w2048_ttt5k_20260808" in launcher
    assert "drm_w2048_ttt5k_adamw_rl_20260808" in launcher
    assert "BEHAVIOR_SHA256=64804c989304564a48ff9bb8e81bf6cd0d5f086732b453460abc25743507b7ff" in launcher
    assert "REFERENCE_SHA256=f603c5d8033712b4df3a2a5260482b157b9fedb4c2a8993efa88a185ce2b4d0b" in launcher
    assert 'metadata["optimizer"] == "adamw"' in launcher
    assert 'metadata["seed"] == 820081' in launcher
    assert "--prompts 96" in launcher
    assert "--group-size 3" in launcher
    assert "--token-temperature 0.9" in launcher
    assert "--position-temperature 0.5" in launcher
    assert "WANDB_MODE=disabled" in launcher
    assert "/media/jcole75/8T" in launcher
