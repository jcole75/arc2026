from pathlib import Path


def test_stepwise_flow_joint_launcher_is_a_matched_normalization_ablation() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_stepwise_flow_joint_rl.sh"
    ).read_text(encoding="utf-8")

    assert "https://arxiv.org/abs/2603.28718" in launcher
    assert "TP_GRPO_INSPIRED_RL_COMPLETE" in launcher
    assert "joint_adjacent_one_shot" in launcher
    assert "--stepwise-advantage-coef 1" in launcher
    assert "--gradient-boundaries 4" in launcher
    assert "--gradient-boundary-selection stratified_uniform_all" in launcher
    assert "RL_SEED=820082" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--group-size 4" in launcher
    assert "--optimizer adam_atan2" in launcher
    assert "--learning-rate 1e-6" in launcher
    assert "matched_adjacent_winner" in launcher
    assert "stepwise_joint_boundary_abs_ratio" in launcher
    assert "STEPWISE_FLOW_JOINT_RL_COMPLETE" in launcher


def test_stepwise_flow_joint_launcher_does_not_use_query_labels_for_training() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_stepwise_flow_joint_rl.sh"
    ).read_text(encoding="utf-8")

    train_command = launcher.split('"$PY" -u train_drm_rl.py', 1)[1].split(
        "fi\n", 1
    )[0]
    assert '--data-path "$TRAIN_DATA"' in train_command
    assert "SUITES" not in train_command
    assert "eval_seed" not in train_command


def test_joint_temporal_diagnostics_are_written_to_durable_metrics() -> None:
    trainer = (
        Path(__file__).resolve().parents[1] / "train_drm_rl.py"
    ).read_text(encoding="utf-8")

    for key in (
        '"stepwise_joint_boundary_abs_first"',
        '"stepwise_joint_boundary_abs_last"',
        '"stepwise_joint_boundary_abs_ratio"',
        '"stepwise_joint_max_abs_boundary_fraction"',
    ):
        assert key in trainer
