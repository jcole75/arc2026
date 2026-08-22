from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.train_drm_path_critic_calibration import (
    _select_milestone,
    _exact_critic_update,
    _vgb_gate,
    binary_auc,
    calibration_report,
    concatenate_holdout_buffer,
    deterministic_task_split,
    elastic_recurrence_control_step,
    score_calibration_metrics,
)


def test_terminal_selection_does_not_reuse_holdout_to_choose_checkpoint() -> None:
    def report(auc: float) -> dict[str, dict[str, float]]:
        return {
            "exact_critic": {
                "exact_auc": auc,
                "exact_top1_recall": auc,
                "reward_pearson": auc,
                "reward_mae": 1.0 - auc,
            }
        }

    milestones = [
        {"step": 25, "report": report(0.99)},
        {"step": 200, "report": report(0.60)},
    ]

    assert _select_milestone(milestones, "best")["step"] == 25
    assert _select_milestone(milestones, "terminal")["step"] == 200


def test_deterministic_task_split_has_exact_stable_task_holdout() -> None:
    identifiers = [0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    train_a, held_a = deterministic_task_split(
        identifiers, holdout_fraction=0.2, seed=17
    )
    train_b, held_b = deterministic_task_split(
        reversed(identifiers), holdout_fraction=0.2, seed=17
    )

    assert (train_a, held_a) == (train_b, held_b)
    assert len(held_a) == 2
    assert set(train_a).isdisjoint(held_a)
    assert sorted(train_a + held_a) == list(range(1, 11))


def test_preupdate_holdout_uses_first_valid_elastic_recurrence_step() -> None:
    assert elastic_recurrence_control_step(0) == 1
    assert elastic_recurrence_control_step(1) == 1
    assert elastic_recurrence_control_step(7) == 7
    with pytest.raises(ValueError, match="non-negative"):
        elastic_recurrence_control_step(-1)


def test_binary_auc_is_tie_aware() -> None:
    labels = torch.tensor([True, True, False, False])
    assert binary_auc(torch.tensor([3.0, 2.0, 1.0, 0.0]), labels) == 1.0
    assert binary_auc(torch.ones(4), labels) == 0.5
    assert binary_auc(torch.tensor([0.0, 1.0, 2.0, 3.0]), labels) == 0.0
    assert binary_auc(torch.ones(3), torch.ones(3, dtype=torch.bool)) is None


def test_holdout_buffer_requires_one_target_row_per_feature_row() -> None:
    features = [torch.zeros(4, 6, 13)]
    payload = concatenate_holdout_buffer(
        features,
        [torch.zeros(6)],
        [torch.zeros(6, dtype=torch.bool)],
        [torch.arange(6)],
    )
    assert payload["features"].shape[:2] == (4, 6)
    assert payload["rewards"].shape == (6,)

    with pytest.raises(ValueError, match="must align"):
        concatenate_holdout_buffer(
            features + features,
            [torch.zeros(6)],
            [torch.zeros(6, dtype=torch.bool)],
            [torch.arange(6)],
        )


def test_score_calibration_measures_sibling_exact_recall() -> None:
    exact = torch.tensor([False, True, True, False])
    rewards = torch.tensor([0.0, 3.0, 3.0, 0.0])
    scores = torch.tensor([[0.0, 2.0, 2.0, 0.0], [0.0, 1.0, 1.0, 0.0]])

    metrics = score_calibration_metrics(
        scores, rewards, exact, group_size=2
    )

    assert metrics["exact_auc"] == 1.0
    assert metrics["exact_top1_rate"] == 1.0
    assert metrics["exact_oracle_group_rate"] == 1.0
    assert metrics["exact_top1_recall"] == 1.0
    assert metrics["exact_positive_trajectories"] == 2


def test_calibration_report_compares_identical_partial_states() -> None:
    hidden_size = 3
    features = torch.zeros(2, 4, hidden_size + 9)
    # Confidence is anti-correlated, entropy is positively correlated after
    # negation, and the critic is perfect.
    features[..., hidden_size + 2] = torch.tensor([1.0, 0.0, 0.0, 1.0])
    features[..., hidden_size + 4] = torch.tensor([1.0, 0.0, 0.0, 1.0])
    features[..., hidden_size + 6] = 0.5
    features[..., hidden_size + 7] = 0.5
    exact = torch.tensor([False, True, True, False])
    rewards = exact.to(torch.float32) * 3.0
    critic_scores = rewards.unsqueeze(0).expand(2, -1)

    report = calibration_report(
        critic_scores,
        features,
        rewards,
        exact,
        hidden_size=hidden_size,
        group_size=2,
    )

    assert set(report) == {
        "critic",
        "confidence_mean",
        "negative_entropy_mean",
        "stability",
        "agreement",
    }
    assert report["critic"]["exact_auc"] == 1.0
    assert report["confidence_mean"]["exact_auc"] == 0.0
    assert report["negative_entropy_mean"]["exact_auc"] == 1.0


def test_vgb_gate_requires_margin_over_every_label_free_baseline() -> None:
    base = {
        "reward_mae": 1.0,
        "reward_rmse": 1.0,
        "reward_pearson": 0.4,
        "exact_auc": 0.6,
        "exact_positive_observations": 8,
        "exact_negative_observations": 8,
        "exact_positive_trajectories": 2,
        "exact_negative_trajectories": 2,
        "exact_top1_rate": 0.5,
        "exact_oracle_group_rate": 1.0,
        "exact_top1_recall": 0.5,
        "exact_oracle_groups": 4,
    }
    report = {
        "exact_critic": {
            **base,
            # Exact classification need not regress the distinct shaped reward.
            "reward_pearson": 0.0,
            "exact_auc": 0.8,
            "exact_top1_recall": 0.8,
        },
        "reward_critic": {**base, "reward_pearson": 0.8},
        "confidence_mean": dict(base),
        "negative_entropy_mean": dict(base),
        "stability": dict(base),
        "agreement": dict(base),
    }
    assert _vgb_gate(report)["passed"] is True

    report["agreement"]["exact_auc"] = 0.79
    assert _vgb_gate(report)["passed"] is False


def test_exact_critic_update_is_class_balanced_and_changes_head() -> None:
    from models.drm_rl import PathStateCritic

    torch.manual_seed(3)
    critic = PathStateCritic(5, hidden_dim=8)
    target = PathStateCritic(5, hidden_dim=8)
    target.load_state_dict(critic.state_dict())
    target.requires_grad_(False)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-2)
    before = {key: value.detach().clone() for key, value in critic.state_dict().items()}
    metrics = _exact_critic_update(
        critic,
        target,
        optimizer,
        torch.randn(2, 4, 5),
        torch.tensor([True, False, False, False]),
        epochs=1,
        polyak=0.9,
    )
    assert metrics["exact_critic/positive_fraction"] == 0.25
    assert metrics["exact_critic/positive_weight"] == 3.0
    assert metrics["exact_critic/train_bce"] > 0
    assert any(
        not torch.equal(before[key], value)
        for key, value in critic.state_dict().items()
    )


def test_gh200_launcher_is_serialized_and_uses_heldout_calibration() -> None:
    launcher = Path("scripts/run_gh200_w2048_path_critic_calibration.sh").read_text()

    assert "DRM_WAIT_MARKER:?" in launcher
    assert "train_drm_path_critic_calibration.py" in launcher
    assert "--holdout-fraction 0.20" in launcher
    assert "--calibration-prompts 32" in launcher
    assert "WANDB_MODE=online" in launcher
