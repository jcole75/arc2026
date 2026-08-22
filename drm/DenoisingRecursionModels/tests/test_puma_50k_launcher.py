from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_puma_50k_matrix.sh"
CONFIG = ROOT / "configs" / "cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_puma.yaml"


def test_puma_50k_config_is_output_only_and_resumable_from_source() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    assert "halt_detached_edit_elastic_anchored" in text
    assert "input_denoising" not in text
    assert "progressive_unmasking: true" in text
    assert "progressive_unmasking_fraction: 0.25" in text
    assert "progressive_unmasking_reveals_per_step: 64" in text
    assert "progressive_unmasking_initialize_from_ordinary_step: 1600000" in text
    assert "optimizer: adam_atan2" in text
    assert "save_optimizer_state: true" in text


def test_puma_50k_launcher_is_matched_guarded_and_resumable() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "PUMA_GPU_SMOKE_COMPLETE" in text
    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in text
    assert "PUMA_QUEUE_RELEASE" in text
    assert '"$QUEUE_RELEASE_MARKER"' in text
    assert "step_1600000" in text
    assert "step_1650000" in text
    assert "SOURCE_CHECKPOINT_SHA256" in text
    assert "SOURCE_CONFIG_SHA256" in text
    assert "reused_matched_random_mask_control" in text
    assert '"data_sampling_weights=[0.80,0.15,0.05]"' in text
    assert 'realized_examples_per_batch": [51, 10, 3]' in text
    assert "dynamic_online_augmentation" in text
    assert 'global_batch_size="$TRAIN_BATCH"' in text
    assert "resume_checkpoint_state=true" in text
    assert "data_seed_offset=\"$resume_step\"" in text
    assert "run_arm puma25 0.25" in text
    assert "run_arm puma50 0.50" in text
    assert "run_arm puma100 1.00" in text
    assert "PUMA_50K_MATRIX_COMPLETE" in text


def test_puma_50k_launcher_audits_buffer_and_keeps_all_checkpoints() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'payload["progressive_unmasking_buffer"]' in text
    assert 'state["reveals_per_step"] == 64' in text
    assert 'state["stage"].numel() == 64' in text
    assert 'checkpoint_interval_steps=5000' in text
    assert 'checkpoint_keep=12' in text


def test_puma_smoke_relay_requires_both_resumed_checkpoints() -> None:
    text = (ROOT / "scripts" / "relay_local_puma_smoke_to_gh200.sh").read_text(
        encoding="utf-8"
    )
    assert "PUMA_GPU_SMOKE_COMPLETE" in text
    assert 'checkpoints/step_4' in text
    assert 'checkpoints/step_8' in text
    assert "smoke_attestation.json" in text
    assert "step_4_sha256" in text
    assert "step_8_sha256" in text
    assert "PUMA_GPU_SMOKE_RELAY_COMPLETE" in text
