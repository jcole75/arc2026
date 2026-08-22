from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_dispo_c0125_seed_replication.sh"


def test_replication_is_independent_seed_and_matched_reduced_suite() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "GLOBAL_ACTION_NORMALIZATION_TERMINAL" in text
    assert "RL_SEED=820232" in text
    assert "EVAL_SEED=20260810" in text
    assert "--fixed-state-step-coef 0.125" in text
    assert "--fixed-state-branches 2" in text
    assert "--fixed-state-late-power 4" in text
    assert "--reinforce-action-score exact_augmented" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "100000" not in text and "hard100" not in text and "full120" not in text


def test_replication_fails_closed_and_audits_real_update() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "implementation_sha256.json" in text
    assert "post-wait implementation drift" in text
    assert "validate_short_horizon_ttt_source.py" in text
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "maximum_behavior_replay_delta_abs" in text
    assert "max(d)<=1e-3" in text
    assert "CUDA_SMOKE_COMPLETE" in text


def test_replication_uses_conservative_selection_and_global_cleanup() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'r["tag"]=="ttt_source"' in text
    assert "exact tie: source, then lower clipping and mean gradient" in text
    assert 'row["tag"] in {"ttt_source",winner["tag"]}' in text
    assert 'observed==row["checkpoint_sha256"]' in text
    assert 'Path(row["path"]).unlink()' in text
    assert '"protected_source"' in text
    assert "DISPO_C0125_SEED_REPLICATION_TERMINAL" in text
