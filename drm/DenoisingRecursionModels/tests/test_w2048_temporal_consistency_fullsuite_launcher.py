from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_temporal_consistency_fullsuite.sh"


def test_fullsuite_temporal_launcher_uses_correct_lineage_and_nested_ladder() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "ttt/source/step_6250" in text
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    for views in (16, 32, 128):
        assert f"nestedv1_aug{views}_seed20260808" in text
    assert "TRAFL_FULLSUITE_TERMINAL" in text
    assert 'set(x) == {"8", "16", "32", "64"}' in text
    assert 'row["is_nested_prefix"] is True' in text
    assert 'row["nested_prefix_groups"] == 220' in text
    assert 'row["canonical_view_match_groups"] == 220' in text


def test_fullsuite_temporal_launcher_has_real_batch_screen_and_matched_arms() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "for batch in 8 12 16" in text
    assert '"examples_per_second":batch*rate' in text
    assert "temporal_consistency_weight=0.05" in text
    assert "ARMS=(control td001 td005)" in text
    assert "optimizer=adam_atan2" in text
    assert "lr=1e-4" in text and "lr_warmup_steps=0" in text
    assert "augment_translate=true" in text
    assert "TEMPORARY_CHECKPOINTS_CLEANED" in text
    assert "FORMAL_RECOVERY_ARTIFACTS_CLEANED" in text
    assert "training_state_step_*.pt" in text
    assert "-name 'step_250'" in text


def test_fullsuite_temporal_launcher_uses_futility_then_confirmation_gates() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "futility-only" in text
    assert 'evaluate_arm "$arm" 16' in text
    assert "evaluate_arm control 32" in text
    assert 'evaluate_arm control 128; evaluate_arm "$BEST_TD" 128' in text
    assert "selection_uses_query_labels" in text


def test_fullsuite_temporal_launcher_fails_closed_on_reuse() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'Path(x["checkpoint"])==checkpoint' in text
    assert 'assert len(q)==272 and len({r["task_name"] for r in q})==220' in text
    assert '"arc15_hard100":100,"arc2_full120":172' in text
    assert "refusing invalid existing metrics" in text
    validation = text.index('Path(x["checkpoint"])==checkpoint')
    marker = text.index('touch "$RUN/TEMPORAL_CONSISTENCY_FULLSUITE_TERMINAL"')
    assert validation < marker
