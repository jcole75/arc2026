from pathlib import Path


def test_lp_reg_launcher_is_matched_full_suite_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_lp_reg_rl.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_RL_ZVP_TRANSFER_COMPLETE" in launcher
    assert "recommended_inference_batch" in launcher
    assert 'global_batch_size="$EVAL_BATCH"' in launcher
    assert "ttt/source/step_6250" in launcher
    assert "source_ttt_examples=100000" in launcher
    assert "oracle['source']==48" in launcher
    assert "oracle['source']==max(oracle.values())" in launcher
    assert "RL_STEP=125" in launcher
    assert "--optimizer adamw" in launcher
    assert "--learning-rate 1e-6" in launcher
    assert "--prompt-batch-size 8" in launcher
    assert "--group-size 4" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--gradient-boundaries 4" in launcher
    assert "train_arm scalar 0" in launcher
    assert "train_arm lp_reg 1" in launcher
    assert "--lp-reg-percentile 0.01" in launcher
    assert "--lp-reg-min-p-ratio 0.02" in launcher
    assert "lp_reg_coefficient=1.0 treatment only" in launcher
    assert "--taco-diagnostics" in launcher
    assert "float(m['taco_coef'])==0" in launcher
    assert "taco_diagnostics=true in both arms" in launcher
    assert "scripts/summarize_advantage_collapse.py" in launcher
    assert "taco_factorial_gate_passed" in launcher
    assert "promote_matched_factorial" in launcher
    assert "this gate never changes the current run" in launcher
    assert "ACL 2026" in launcher
    assert "assert len(queries)==272" in launcher
    assert "'arc15_hard100':100,'arc2_full120':172" in launcher
    assert "evaluate_arm scalar 32" in launcher
    assert "evaluate_arm lp_reg 32" in launcher
    assert "evaluate_arm scalar 128" in launcher
    assert "evaluate_arm lp_reg 128" in launcher
    assert "LP_REG_RL_COMPLETE" in launcher
    assert "label-informed global high-oracle diagnostic" in launcher
    assert "not deployable and not an unbiased source comparison" in launcher
    assert "+evaluators.0.save_view_diagnostics=" in launcher
    assert "scripts/replay_arc_airv_prefixes.py" in launcher
    assert "--prefix-budgets 8 16 32 64 128" in launcher
