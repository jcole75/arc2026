from pathlib import Path


def test_early_step_focus_launcher_is_matched_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_early_step_focus_rl.sh"
    ).read_text(encoding="utf-8")

    assert "TACO_FACTORIAL_COMPLETE" in launcher
    assert "waiting for serialized conditional TACO factorial" in launcher
    assert "ttt/matched_control/step_6250" in launcher
    assert "source_ttt_examples=100000" in launcher
    assert "RL_STEP=125" in launcher
    assert "--optimizer adamw" in launcher
    assert "--learning-rate 1e-6" in launcher
    assert "--prompt-batch-size 8" in launcher
    assert "--group-size 4" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--gradient-boundaries 4" in launcher
    assert 'train_arm early_half early_half' in launcher
    assert 'train_arm late_half late_half' in launcher
    assert "rollout_horizon=16 full steps in both arms" in launcher
    assert "paper_mapping=credit-location test only" in launcher
    assert "assert len(queries)==272" in launcher
    assert "'arc15_hard100':100,'arc2_full120':172" in launcher
    assert "full ARC-AGI-2 pass@2" in launcher
    assert "EARLY_STEP_FOCUS_RL_COMPLETE" in launcher


def test_early_step_focus_choices_are_exposed_by_trainer() -> None:
    trainer = (Path(__file__).resolve().parents[1] / "train_drm_rl.py").read_text(
        encoding="utf-8"
    )
    assert '"early_half"' in trainer
    assert '"late_half"' in trainer
    assert "def _half_window_boundary_indices(" in trainer
