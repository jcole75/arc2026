from pathlib import Path

import numpy as np
import pytest
import torch

from pretrain import _init_eval_trajectory_items, _record_eval_trajectory_step
from scripts.diagnose_step_grpo_halting import _auc, summarize


def _trajectory(exact_steps: set[int], q: list[float], answer: list[float]):
    labels = [2, 3, -100, -100]
    predictions = []
    for step in range(len(q)):
        predictions.append([2, 3, 0, 0] if step in exact_steps else [2, 4, 0, 0])
    return {
        "predictions": predictions,
        "labels": labels,
        "q_halt_probs": q,
        "geometric_mean_selected_token_probs": answer,
    }


def test_eval_trajectory_records_paper_answer_confidence() -> None:
    batch = {
        "inputs": torch.tensor([[2, 3, 0, 0]]),
        "labels": torch.tensor([[2, 3, -100, -100]]),
        "puzzle_identifiers": torch.tensor([7]),
    }
    items = _init_eval_trajectory_items(batch)
    logits = torch.zeros(1, 4, 5)
    logits[0, 0, 2] = 3.0
    logits[0, 1, 3] = 1.0
    preds = {
        "preds": torch.tensor([[2, 3, 0, 0]]),
        "logits": logits,
        "q_halt_logits": torch.tensor([0.0]),
    }
    _record_eval_trajectory_step(items, preds, inference_step=1, timestep=10)
    expected = torch.log_softmax(logits, -1)[0, :2].gather(
        -1, torch.tensor([[2], [3]])
    ).mean()
    assert items[0]["mean_selected_token_log_probs"] == pytest.approx([float(expected)])
    assert items[0]["geometric_mean_selected_token_probs"] == pytest.approx(
        [float(expected.exp())]
    )


def test_answer_confidence_uses_predicted_extent_not_target_extent() -> None:
    batch = {
        "inputs": torch.tensor([[2, 3, 0, 0]]),
        # The target has three valid cells, but the emitted answer has two.
        "labels": torch.tensor([[2, 3, 4, -100]]),
        "puzzle_identifiers": torch.tensor([7]),
    }
    items = _init_eval_trajectory_items(batch)
    logits = torch.zeros(1, 4, 5)
    logits[0, 0, 2] = 3.0
    logits[0, 1, 3] = 1.0
    logits[0, 2, 4] = -5.0
    preds = {
        "preds": torch.tensor([[2, 3, 0, 0]]),
        "logits": logits,
        "q_halt_logits": torch.tensor([0.0]),
    }
    _record_eval_trajectory_step(items, preds, inference_step=1, timestep=10)
    expected = torch.log_softmax(logits, -1)[0, :2].gather(
        -1, torch.tensor([[2], [3]])
    ).mean()
    assert items[0]["mean_selected_token_log_probs"] == pytest.approx(
        [float(expected)]
    )


def test_tie_aware_auc() -> None:
    assert _auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert _auc(np.ones(4), np.array([0, 0, 1, 1])) == 0.5
    assert _auc(np.ones(3), np.ones(3, dtype=bool)) is None


def test_step_grpo_gate_promotes_safe_early_exit() -> None:
    trajectories = [
        _trajectory({2, 3, 4}, [0.1, 0.2, 0.9, 0.95, 0.99], [0.1, 0.2, 0.9, 0.95, 0.99]),
        _trajectory({3, 4}, [0.1, 0.2, 0.4, 0.9, 0.99], [0.1, 0.2, 0.4, 0.9, 0.99]),
        _trajectory(set(), [0.1, 0.2, 0.3, 0.4, 0.49], [0.1, 0.2, 0.3, 0.4, 0.49]),
        _trajectory(set(), [0.1, 0.2, 0.3, 0.4, 0.49], [0.1, 0.2, 0.3, 0.4, 0.49]),
    ]
    result = summarize(
        trajectories,
        thresholds=(0.5, 0.8, 0.9),
        minimum_exit_step=2,
        minimum_exact_retention=1.0,
        minimum_compute_saving=0.1,
        minimum_calibration_auc=0.6,
    )
    gate = result["promotion_gate"]
    assert gate["promote_step_grpo_halt_arm"] is True
    assert gate["selected_policy"]["exact_retention"] == 1.0
    assert gate["selected_policy"]["compute_saving_fraction"] > 0.1


def test_step_grpo_gate_rejects_uncalibrated_confidence() -> None:
    trajectories = [
        _trajectory({4}, [0.9] * 5, [0.9] * 5),
        _trajectory(set(), [0.9] * 5, [0.9] * 5),
    ]
    result = summarize(
        trajectories,
        thresholds=(0.5, 0.8),
        minimum_exit_step=2,
        minimum_exact_retention=0.99,
        minimum_compute_saving=0.1,
        minimum_calibration_auc=0.6,
    )
    assert result["promotion_gate"]["promote_step_grpo_halt_arm"] is False


def test_step_grpo_gate_does_not_confuse_time_progress_with_calibration() -> None:
    # Confidence rises perfectly with diffusion time but is identical across
    # correct and incorrect examples at every boundary. A pooled AUC is thus
    # optimistic, while each valid within-boundary AUC is exactly chance.
    scores = [0.1, 0.2, 0.9, 0.95, 0.99]
    trajectories = [
        _trajectory({2, 3, 4}, scores, scores),
        _trajectory({2, 3, 4}, scores, scores),
        _trajectory(set(), scores, scores),
        _trajectory(set(), scores, scores),
    ]
    result = summarize(
        trajectories,
        thresholds=(0.8,),
        minimum_exit_step=2,
        minimum_exact_retention=1.0,
        minimum_compute_saving=0.1,
        minimum_calibration_auc=0.6,
    )

    calibration = result["calibration"]
    assert calibration["q_halt_pooled_step_exact_auc"] > 0.6
    assert calibration["q_halt_step_exact_auc"] == pytest.approx(0.5)
    assert calibration["q_halt_valid_boundary_auc_count"] == 3
    assert result["promotion_gate"]["promote_step_grpo_halt_arm"] is False


def test_step_grpo_launcher_is_support_only_and_serialized() -> None:
    launcher = (
        Path(__file__).parents[1]
        / "scripts"
        / "run_gh200_w2048_step_grpo_halting_diagnostic.sh"
    ).read_text()
    assert "TOKEN_EXACT_SMALL_CONFLICT_COMPLETE" in launcher
    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher
    assert 'test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"' in launcher
    assert "nvidia-smi --query-compute-apps=pid" in launcher
    assert "--split train" in launcher
    assert "--skip-evaluators" in launcher
    assert "eval_trajectory_mode=all" in launcher
    assert "optimizer_updates" in launcher
    assert "macro mean of within-boundary exact AUCs" in launcher
    assert "pooled_step_exact_auc" in launcher
    assert "STEP_GRPO_HALTING_DIAGNOSTIC_COMPLETE" in launcher
