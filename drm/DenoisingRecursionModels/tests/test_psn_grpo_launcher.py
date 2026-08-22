from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_psn_grpo.sh"
SELF_AWARE = ROOT / "scripts" / "run_gh200_w2048_self_aware_scheduler_rl.sh"


def test_psn_launcher_is_gated_matched_and_full_suite() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "PARAMETER_NOISE_FRONTIER_COMPLETE" in text
    assert "quality_guard_passed" in text
    assert "std>0" in text
    assert "--rollout-parameter-noise-relative-std 0" in text
    assert '--rollout-parameter-noise-relative-std "$std"' in text
    assert "--psn-importance-cap 10" in text
    assert "--augmentation-views 2" in text
    assert "dynamic_online_complete_augmentations=true" in text
    assert "for candidate in 4 8 12" in text
    assert "selection_uses_reward_metrics':False" in text
    assert "memory_headroom_fraction" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug128_seed20260808" in text
    assert "--objective psn" not in text  # objective is selected from arm scale
    assert "objective=psn" in text
    assert "PSN_FORMAL_TERMINAL" in text


def test_self_aware_waits_for_psn_formal_terminal() -> None:
    text = SELF_AWARE.read_text(encoding="utf-8")
    assert "drm_w2048_conjoint50k_psn_grpo_20260811" in text
    assert "PSN_FORMAL_TERMINAL" in text


def test_psn_metrics_and_cleanup_are_fail_closed() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "candidate_diagnostics.json" in text
    assert "assert len(queries) == 272" in text
    assert 'assert len({row["task_name"] for row in queries}) == 220' in text
    assert "refusing invalid existing PSN metrics" in text
    assert "POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" in text
    assert "training_state_step_*.pt" in text
    assert text.index("POSTTRAIN_RECOVERY_CLEANUP_COMPLETE") < text.index(
        'touch "$RUN_ROOT/PSN_FORMAL_COMPLETE"'
    )
