from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_maskgrpo_truncation_is_a_matched_scheduler_aware_udm_arm() -> None:
    trainer = (ROOT / "train_drm_rl.py").read_text(encoding="utf-8")
    base = (ROOT / "scripts/run_gh200_w2048_udm_grpo_rl.sh").read_text(
        encoding="utf-8"
    )
    wrapper = (
        ROOT / "scripts/run_gh200_w2048_maskgrpo_truncation_rl.sh"
    ).read_text(encoding="utf-8")
    monitor = (
        ROOT / "scripts/monitor_w2048_maskgrpo_truncation_queue.sh"
    ).read_text(encoding="utf-8")

    assert 'choices=("very_high_noise", "high_noise", "uniform")' in trainer
    assert "all_ratios >= 0.8" in trainer
    assert 'UDM_TIMESTEP_REGION="${DRM_UDM_TIMESTEP_REGION:-high_noise}"' in base
    assert '--udm-timestep-region "$UDM_TIMESTEP_REGION"' in base
    assert "DRM_UDM_TIMESTEP_REGION=very_high_noise" in wrapper
    assert "DRM_UDM_ARM_LABEL=udm_grpo_maskratio80_3" in wrapper
    assert "SIGNAL_RICH_TTT_COMPLETE" in wrapper
    assert "MASKGRPO_TRUNCATION_RL_COMPLETE" in wrapper
    assert "drm_w2048_maskgrpo_truncation_rl_20260810" in monitor
