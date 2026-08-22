from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_global_action_normalization.sh"


def test_global_action_launcher_is_reduced_matched_and_terminal_gated() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "DISPO_COEF_SWEEP_TERMINAL" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "--reinforce-token-normalization global_action_mean" in text
    assert "--reinforce-action-score normalized" in text
    assert "--gradient-boundary-selection uniform" in text
    assert "--policy-epochs 1" in text
    assert "--steps \"$RL_STEPS\"" in text
    assert "evaluators.0.pass_Ks=[1,2,5,8]" in text
    assert "arc15_hard100" not in text
    assert "arc2_full120" not in text
    assert "implementation_sha256.json" in text
    assert "post-wait implementation drift" in text
    assert '"evaluate_checkpoint.py"' in text
    assert '"scripts/run_gh200_w2048_global_action_normalization.sh"' in text


def test_global_action_launcher_audits_and_cleans_loser() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "selected_token_action_count" in text
    assert "global_action_beats_boundary_mean" in text
    assert "checkpoint_cleanup.json" in text
    assert 'row["tag"] in {"ttt_source",winner["tag"]}' in text
    assert 'observed==row["checkpoint_sha256"]' in text
    assert 'Path(row["path"]).unlink()' in text
    assert '"protected_source"' in text
    assert "GLOBAL_ACTION_NORMALIZATION_TERMINAL" in text
    assert 'rows=list(json.load(open(coef_root/"summary.json"))["rows"])' in text
    assert 'fraction_above_max_grad_norm' in text
    assert 'r["tag"]=="ttt_source"' in text
    assert "exact tie: source, then lower clipping and mean gradient" in text
