from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess

import torch

from models.drm_rl import (
    RevocableSchedulerHead,
    load_revocable_scheduler_checkpoint,
    policy_log_probs,
    retained_cell_correctness_reward,
    sample_scheduler_actions,
    scheduler_position_log_prob,
    self_aware_scheduler_reward,
)
from train_revocable_scheduler import (
    CONFIDENCE_REFERENCE_POLICY_SEMANTICS,
    FEATURE_SCHEMA,
    LATENT_UPM_FEATURE_SCHEMA,
    LATENT_UPM_POLICY_SEMANTICS,
    POLICY_SEMANTICS,
    REMEDI_FEATURE_SCHEMA,
    REMEDI_POLICY_SEMANTICS,
    _has_scheduler_signal,
    _scheduler_advantages,
    save_scheduler_checkpoint,
    scheduler_ppo_loss,
)


def _head() -> RevocableSchedulerHead:
    return RevocableSchedulerHead(
        input_dim=6,
        hidden_dim=8,
        num_heads=2,
        num_layers=1,
        feedforward_dim=16,
    )


def _config() -> dict[str, int]:
    return {
        "input_dim": 6,
        "hidden_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "feedforward_dim": 16,
    }


def test_scheduler_ppo_updates_only_scheduler_parameters() -> None:
    scheduler = _head()
    features = torch.randn(4, 4, 6)
    eligible = torch.ones(4, 4, dtype=torch.bool)
    with torch.no_grad():
        scores = scheduler(features, eligible)
        actions = sample_scheduler_actions(
            scores,
            eligible,
            keep_count=torch.full((4,), 2),
            generator=torch.Generator().manual_seed(7),
        )
    records = [
        {
            "features": features,
            "eligible": eligible,
            "position_order": actions.position_order,
            "keep_counts": torch.full((4,), 2),
            "old_log_prob": actions.position_log_prob,
        }
    ]
    advantages = torch.tensor([-1.0, 1.0, -0.5, 0.5])

    loss, metrics = scheduler_ppo_loss(
        scheduler,
        records,
        advantages,
        clip_width=0.5,
        entropy_coefficient=1e-3,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert metrics["active_boundary_fraction"].item() == 1.0
    assert metrics["clip_fraction"].item() == 0.0
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in scheduler.parameters())


def test_boundary_specific_advantages_can_supply_scheduler_credit() -> None:
    scheduler = _head()
    features = torch.randn(4, 4, 6)
    eligible = torch.ones(4, 4, dtype=torch.bool)
    records = []
    generator = torch.Generator().manual_seed(9)
    for _ in range(2):
        with torch.no_grad():
            actions = sample_scheduler_actions(
                scheduler(features, eligible),
                eligible,
                keep_count=torch.full((4,), 2),
                generator=generator,
            )
        records.append(
            {
                "features": features,
                "eligible": eligible,
                "position_order": actions.position_order,
                "keep_counts": torch.full((4,), 2),
                "old_log_prob": actions.position_log_prob,
            }
        )

    # Terminal rewards may tie while the selections made at a boundary do not.
    advantages = torch.tensor([[-1.0, 1.0, -0.5, 0.5], [0.5, -0.5, 1.0, -1.0]])
    loss, _ = scheduler_ppo_loss(
        scheduler,
        records,
        advantages,
        clip_width=0.5,
        entropy_coefficient=0.0,
    )
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in scheduler.parameters())


def test_confidence_reference_uses_trajectory_upo_surrogate() -> None:
    scheduler = RevocableSchedulerHead(
        input_dim=6,
        hidden_dim=8,
        num_heads=2,
        num_layers=1,
        feedforward_dim=16,
        prior_feature_index=0,
        prior_logit_scale=20.0,
        prior_transform="identity",
    )
    features = torch.rand(4, 4, 6)
    eligible = torch.ones(4, 4, dtype=torch.bool)
    keep_counts = torch.full((4,), 2)
    with torch.no_grad():
        scores = scheduler(features, eligible)
        actions = sample_scheduler_actions(
            scores,
            eligible,
            keep_count=keep_counts,
            generator=torch.Generator().manual_seed(11),
        )
        exact = scheduler_position_log_prob(
            scores,
            actions.position_order,
            eligible,
            keep_count=keep_counts,
            normalize_by_keep_count=False,
        )
    records = [
        {
            "features": features,
            "eligible": eligible,
            "position_order": actions.position_order,
            "keep_counts": keep_counts,
            "old_log_prob": actions.position_log_prob,
            "old_trajectory_log_prob": exact,
            "reference_trajectory_log_prob": exact,
        }
    ]

    loss, metrics = scheduler_ppo_loss(
        scheduler,
        records,
        torch.zeros(4),
        clip_width=0.5,
        entropy_coefficient=0.0,
        reference_kl_coefficient=1e-4,
    )
    loss.backward()

    assert torch.isfinite(loss)
    torch.testing.assert_close(metrics["reference_trajectory_log_ratio"], torch.zeros(4))
    torch.testing.assert_close(metrics["reference_importance_ratio"], torch.ones(4))
    assert any(parameter.grad is not None for parameter in scheduler.parameters())


def test_retained_cell_reward_scores_only_selected_cells() -> None:
    labels = torch.tensor([[2, 3, -100, -100], [2, 3, -100, -100]])
    retained = torch.tensor([[2, 12, 12, 12], [4, 3, 5, 12]])

    rewards, metrics = retained_cell_correctness_reward(
        retained,
        labels,
        mask_token_id=12,
        invalid_weight=0.25,
    )

    assert torch.allclose(rewards, torch.tensor([1.0, 0.25]))
    assert torch.allclose(metrics["correct_fraction"], torch.tensor([1.0, 1 / 3]))
    assert torch.allclose(metrics["invalid_fraction"], torch.tensor([0.0, 1 / 3]))
    assert torch.equal(metrics["retained_count"], torch.tensor([1.0, 3.0]))


def test_self_aware_reward_scores_selected_target_likelihood_and_canvas_zero() -> None:
    logits = torch.tensor(
        [
            [
                [0.0, 4.0, 1.0, -1.0, -2.0],
                [0.0, 1.0, 5.0, -1.0, -2.0],
                [3.0, 0.0, -1.0, -2.0, -3.0],
                [2.0, 0.0, -1.0, -2.0, -3.0],
            ],
            [
                [0.0, 4.0, 1.0, -1.0, -2.0],
                [0.0, 1.0, 5.0, -1.0, -2.0],
                [3.0, 0.0, -1.0, -2.0, -3.0],
                [2.0, 0.0, -1.0, -2.0, -3.0],
            ],
        ]
    )
    labels = torch.tensor([[1, 2, -100, -100], [1, 2, -100, -100]])
    order = torch.tensor([[0, 1, 2, 3], [2, 0, 1, 3]])
    keep_counts = torch.tensor([2, 2])

    rewards, metrics = self_aware_scheduler_reward(
        logits,
        labels,
        order,
        keep_count=keep_counts,
        mask_token_id=4,
    )

    log_probs = policy_log_probs(logits, mask_token_id=4, temperature=1.0)
    expected = torch.stack(
        [
            (log_probs[0, 0, 1] + log_probs[0, 1, 2]) / 2,
            (log_probs[1, 2, 0] + log_probs[1, 0, 1]) / 2,
        ]
    )
    torch.testing.assert_close(rewards, expected)
    torch.testing.assert_close(
        metrics["selected_target_accuracy"], torch.ones(2)
    )
    torch.testing.assert_close(metrics["selected_count"], torch.full((2,), 2.0))


def test_self_aware_reward_empty_action_is_inactive_and_zero() -> None:
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[1, 2, -100], [1, 2, -100]])
    order = torch.tensor([[0, 1, 2], [2, 1, 0]])

    rewards, metrics = self_aware_scheduler_reward(
        logits,
        labels,
        order,
        keep_count=0,
        mask_token_id=4,
    )

    torch.testing.assert_close(rewards, torch.zeros(2))
    torch.testing.assert_close(metrics["active"], torch.zeros(2))


def test_scheduler_center_only_advantages_do_not_amplify_tiny_gaps() -> None:
    rewards = torch.tensor([1.0, 1.001, 2.0, 2.0])

    centered, active = _scheduler_advantages(
        rewards,
        group_size=2,
        normalization="center",
    )
    standardized, standardized_active = _scheduler_advantages(
        rewards,
        group_size=2,
        normalization="standardize",
    )

    assert torch.allclose(centered[:2], torch.tensor([-0.0005, 0.0005]), atol=1e-7)
    assert standardized[:2].abs().max() > 0.9
    assert torch.equal(active, torch.tensor([True, False]))
    assert torch.equal(standardized_active, active)


def test_scheduler_signal_gate_skips_ties_and_nonfinite_credit() -> None:
    assert not _has_scheduler_signal(torch.zeros(3, 4))
    assert not _has_scheduler_signal(torch.full((2,), 5e-7))
    assert not _has_scheduler_signal(torch.tensor([0.0, float("nan")]))
    assert _has_scheduler_signal(torch.tensor([0.0, 2e-6]))


def test_saved_scheduler_artifact_round_trips_through_production_loader(
    tmp_path,
) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"frozen DRM")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    scheduler = _head()
    optimizer = torch.optim.AdamW(scheduler.parameters(), lr=3e-5)

    artifact = save_scheduler_checkpoint(
        scheduler,
        optimizer,
        output_dir=tmp_path / "output",
        step=100,
        keep=2,
        source_checkpoint=source,
        source_checkpoint_sha256=source_sha256,
        scheduler_config=_config(),
        training_config={"group_size": 8},
    )
    loaded, payload = load_revocable_scheduler_checkpoint(artifact)

    assert payload["feature_schema"] == FEATURE_SCHEMA
    assert payload["policy_semantics"] == POLICY_SEMANTICS
    assert payload["source_checkpoint_sha256"] == source_sha256
    assert payload["training_step"] == 100
    assert not loaded.training
    assert all(not parameter.requires_grad for parameter in loaded.parameters())


def test_saved_remedi_prior_scheduler_binds_quality_checkpoint(tmp_path) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"frozen DRM")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    quality = tmp_path / "quality.pt"
    quality.write_bytes(b"RemeDi confidence head")
    quality_sha256 = hashlib.sha256(quality.read_bytes()).hexdigest()
    config = {
        "input_dim": 7,
        "hidden_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "feedforward_dim": 16,
        "prior_feature_index": 6,
        "prior_logit_scale": 1.0,
    }
    scheduler = RevocableSchedulerHead(**config)
    optimizer = torch.optim.AdamW(scheduler.parameters(), lr=3e-5)

    artifact = save_scheduler_checkpoint(
        scheduler,
        optimizer,
        output_dir=tmp_path / "output",
        step=500,
        keep=2,
        source_checkpoint=source,
        source_checkpoint_sha256=source_sha256,
        scheduler_config=config,
        training_config={"group_size": 8},
        feature_schema=REMEDI_FEATURE_SCHEMA,
        policy_semantics=REMEDI_POLICY_SEMANTICS,
        quality_head_checkpoint_sha256=quality_sha256,
    )
    loaded, payload = load_revocable_scheduler_checkpoint(artifact)

    assert loaded.input_dim == 7
    assert payload["feature_schema"] == REMEDI_FEATURE_SCHEMA
    assert payload["policy_semantics"] == REMEDI_POLICY_SEMANTICS
    assert payload["quality_head_checkpoint_sha256"] == quality_sha256


def test_saved_confidence_reference_scheduler_round_trips(tmp_path) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"frozen DRM")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    config = {
        "input_dim": 6,
        "hidden_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "feedforward_dim": 16,
        "prior_feature_index": 0,
        "prior_logit_scale": 20.0,
        "prior_transform": "identity",
    }
    scheduler = RevocableSchedulerHead(**config)
    optimizer = torch.optim.AdamW(scheduler.parameters(), lr=3e-5)

    artifact = save_scheduler_checkpoint(
        scheduler,
        optimizer,
        output_dir=tmp_path / "output",
        step=100,
        keep=2,
        source_checkpoint=source,
        source_checkpoint_sha256=source_sha256,
        scheduler_config=config,
        training_config={"reference_kl_coef": 1e-4},
        policy_semantics=CONFIDENCE_REFERENCE_POLICY_SEMANTICS,
    )
    loaded, payload = load_revocable_scheduler_checkpoint(artifact)

    assert loaded.prior_feature_index == 0
    assert loaded.prior_transform == "identity"
    assert loaded.prior_logit_scale == 20.0
    assert payload["policy_semantics"] == CONFIDENCE_REFERENCE_POLICY_SEMANTICS


def test_saved_latent_upm_scheduler_round_trips(tmp_path) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"frozen DRM")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    config = {
        "input_dim": 12,
        "hidden_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "feedforward_dim": 16,
        "feature_mode": "latent_upm",
        "latent_hidden_dim": 8,
    }
    scheduler = RevocableSchedulerHead(**config)
    optimizer = torch.optim.AdamW(scheduler.parameters(), lr=3e-5)

    artifact = save_scheduler_checkpoint(
        scheduler,
        optimizer,
        output_dir=tmp_path / "output",
        step=500,
        keep=2,
        source_checkpoint=source,
        source_checkpoint_sha256=source_sha256,
        scheduler_config=config,
        training_config={"feature_mode": "latent_upm"},
        feature_schema=LATENT_UPM_FEATURE_SCHEMA,
        policy_semantics=LATENT_UPM_POLICY_SEMANTICS,
    )
    loaded, payload = load_revocable_scheduler_checkpoint(artifact)

    assert loaded.feature_mode == "latent_upm"
    assert loaded.latent_hidden_dim == 8
    assert payload["feature_schema"] == LATENT_UPM_FEATURE_SCHEMA
    assert payload["policy_semantics"] == LATENT_UPM_POLICY_SEMANTICS


def test_scheduler_launcher_is_serialized_and_provenance_safe() -> None:
    launcher = Path(__file__).parents[1] / "scripts" / "run_gh200_w2048_revocable_scheduler_rl.sh"
    source = launcher.read_text(encoding="utf-8")

    subprocess.run(["bash", "-n", str(launcher)], check=True)
    assert "DGA_RL_COMPLETE" in source
    assert "--revocable-scheduler-checkpoint" in source
    assert "source_checkpoint_sha256" in source
    assert "arch.diffusion_num_inference_steps" in source
    assert "random confidence" in source
    assert "--boundary-reward-coef" in source
    assert "REVOCABLE_SCHEDULER_RL_COMPLETE" in source


def test_remedi_scheduler_launcher_is_conditional_and_causally_matched() -> None:
    launcher = Path(__file__).parents[1] / "scripts" / "run_gh200_w2048_remedi_scheduler_rl.sh"
    source = launcher.read_text(encoding="utf-8")

    subprocess.run(["bash", "-n", str(launcher)], check=True)
    assert "REMEDI_RL_PRECURSOR_PASSED" in source
    assert "REMEDI_SCHEDULER_RL_SKIPPED" in source
    assert "--quality-head-checkpoint" in source
    assert "--prism-quality-head-checkpoint" in source
    assert "remedi_prior_only" in source
    assert "source_checkpoint_sha256" in source
    assert "quality_head_checkpoint_sha256" in source
    assert "dynamic online complete augmentations" in source
    assert "REMEDI_SCHEDULER_RL_COMPLETE" in source


def test_latent_upm_launcher_is_serialized_and_single_factor() -> None:
    launcher = Path(__file__).parents[1] / "scripts" / "run_gh200_w2048_latent_upm_scheduler_rl.sh"
    source = launcher.read_text(encoding="utf-8")

    subprocess.run(["bash", "-n", str(launcher)], check=True)
    assert "REMEDI_SCHEDULER_RL_COMPLETE" in source
    assert "REVOCABLE_SCHEDULER_RL_COMPLETE" in source
    assert "--feature-mode latent_upm" in source
    assert "frozen final DRM cell states" in source
    assert "dynamic online complete augmentations" in source
    assert "uniform_scheduler" in source
    assert "LATENT_UPM_SCHEDULER_RL_COMPLETE" in source
