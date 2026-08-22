from pathlib import Path


def test_taco_factorial_is_gated_matched_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_taco_factorial_rl.sh"
    ).read_text(encoding="utf-8")

    assert "LP_REG_RL_COMPLETE" in launcher
    assert "taco_factorial_gate_passed" in launcher
    assert "status':'not_promoted'" in launcher
    assert "optimizer_updates':0" in launcher
    assert "TACO_FACTORIAL_COMPLETE" in launcher
    assert "train_arm taco 0" in launcher
    assert "train_arm lp_reg_taco 1" in launcher
    assert "--taco-coef 1" in launcher
    assert "--taco-alpha 0.01" in launcher
    assert "--taco-suppression 0.9" in launcher
    assert "--taco-diagnostics" in launcher
    assert "--optimizer adamw" in launcher
    assert "--learning-rate 1e-6" in launcher
    assert "--prompt-batch-size 8" in launcher
    assert "--group-size 4" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--gradient-boundaries 4" in launcher
    assert "evaluate_arm taco 32" in launcher
    assert "evaluate_arm lp_reg_taco 32" in launcher
    assert "for arm in scalar lp_reg taco lp_reg_taco" in launcher
    assert "airv128_summary.json" in launcher
    assert "'status':'airv128_complete'" in launcher
    assert "assert len(q)==272" in launcher
    assert "'arc15_hard100':100,'arc2_full120':172" in launcher


def test_taco_objective_is_opt_in_and_paper_parameterized() -> None:
    trainer = (Path(__file__).resolve().parents[1] / "train_drm_rl.py").read_text(
        encoding="utf-8"
    )
    assert '"--taco-coef"' in trainer
    assert '"--taco-alpha"' in trainer
    assert '"--taco-suppression"' in trainer
    assert "taco_calibrated_token_policy_loss" in trainer
    assert "TACO requires one-epoch boundary-mean REINFORCE" in trainer
