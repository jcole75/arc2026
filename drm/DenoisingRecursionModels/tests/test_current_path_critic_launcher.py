from pathlib import Path


def test_current_path_critic_is_support_only_task_heldout_gate() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_current_path_critic_calibration.sh"
    ).read_text(encoding="utf-8")

    assert "input_denoising_lite_annealed_aux/step_6250" in launcher
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in launcher
    assert "SOURCE_SHA256=9c871f6d" in launcher
    assert "--steps 200 --prompt-batch-size 8 --group-size 4" in launcher
    assert "--augmentation-views 2 --gradient-boundaries 4" in launcher
    assert "--calibration-prompts 64 --holdout-fraction 0.20" in launcher
    assert "--calibration-selection terminal" in launcher
    assert "calibration_selection=prespecified terminal checkpoint at step 200" in launcher
    assert "query_labels_loaded=false" in launcher
    assert "drm_parameter_updates=0" in launcher
    assert "evaluator-decoded-exact classifier" in launcher
    assert "exact_reward_mode=decoded" in launcher
    assert "reward head plus label-free baselines" in launcher
    assert "policy_rl=not authorized by this diagnostic" in launcher
    assert "VGB_GATE_PASSED" in launcher and "VGB_GATE_REJECTED" in launcher
    assert "CUDA_SMOKE_COMPLETE" in launcher
    assert "--steps 1 --prompt-batch-size 2 --group-size 2" in launcher
    assert "--augmentation-views 2 --gradient-boundaries 2" in launcher
    assert "'exact_critic','target_exact_critic'" in launcher


def test_current_path_critic_is_serialized_after_dev50_spatial_frontier() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_current_path_critic_calibration.sh"
    ).read_text(encoding="utf-8")

    assert "SPATIAL_FRONTIER_SCREEN_COMPLETE" in launcher
    assert "waiting for serialized clean-tail predecessor" in launcher
    assert "waiting for its CUDA context to exit" in launcher
    assert "flock -n 9" in launcher
    assert "PATH_CRITIC_CALIBRATION_COMPLETE" in launcher


def test_path_critic_trainer_declares_decoded_exact_label_semantics() -> None:
    trainer = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "train_drm_path_critic_calibration.py"
    ).read_text(encoding="utf-8")
    assert "exact_label_semantics" in trainer
    assert '"exact_reward_mode": "decoded"' in trainer
    assert "evaluator_maximum_color_rectangle" in trainer
