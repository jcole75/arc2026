from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_short_horizon_dispo_coef_sweep.sh"


def test_coef_sweep_is_gated_and_changes_only_dispo_scale() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "SHORT_HORIZON_EXACT_DISPO_REPLICATION_COMPLETE" in text
    assert 'winner=="exact_augmented_dispo"' in text
    assert 'ratio>=2.0' in text
    assert 'active>=0.10' in text
    assert '"gradient_inflation_rescue"' in text
    assert "c00625:0.0625 c0125:0.125 c025:0.25" in text
    assert "--fixed-state-branches 2" in text
    assert "--fixed-state-late-power 4" in text
    assert "--reinforce-action-score exact_augmented" in text
    assert "--learning-rate 1e-6" in text
    assert "--seed \"$RL_SEED\"" in text


def test_coef_sweep_uses_reduced_suite_and_cleans_new_losers() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "validate_short_horizon_ttt_source.py" in text
    assert "--minimum-examples 24000 --maximum-examples 27000" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "AIRV" not in text or "airv8" in text
    assert "100000" not in text and "hard100" not in text and "full120" not in text
    assert "checkpoint_cleanup.json" in text
    assert "training_state_step_*.pt" in text
    assert "DISPO_COEF_SWEEP_TERMINAL" in text


def test_coef_sweep_preserves_exact_replay_and_activity_audits() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "cohort_lineage_audit.json" in text
    assert "maximum_behavior_replay_delta_abs" in text
    assert "max(d)<=1e-3" in text
    assert "mean_grad_norm" in text
    assert "median_grad_norm" in text
    assert "p90_grad_norm" in text
    assert "fraction_above_max_grad_norm" in text
    assert "mean_fixed_state_active" in text


def test_coef_sweep_uses_conservative_exact_metric_tie_breaks() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'r["tag"]=="ttt_source"' in text
    assert 'fraction_above_max_grad_norm' in text
    assert 'mean_grad_norm' in text
    assert "exact tie: source, then lower clipping and mean gradient" in text


def test_coef_sweep_rechecks_code_lineage_after_wait() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "implementation_parity.json" in text
    assert '"identical_sha256":rows' in text
    assert "post-wait model lineage drift" in text
    assert text.index("post-wait model lineage drift") < text.index(
        "validate_short_horizon_ttt_source.py\" \"$SOURCE_JSON\""
    )
