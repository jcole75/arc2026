from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "queue_gh200_w2048_exact_action_from_ttt_lr_sweep.sh"


def test_queue_requires_complete_cross_lr_short_source() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "TTT_LR_SWEEP_SUMMARY_COMPLETE" in text
    assert 'row=summary["best_short_available"]' in text
    assert 'row["kind"]=="new_short_curve"' in text
    assert 'best_new_short_source.json' in text
    assert 'h==row["checkpoint_sha256"]' in text
    assert 'r["checkpoint_sha256"]==h' in text
    assert 'summary["selection_uses_query_labels"] is True' in text
    assert "RAW_EMA_DIAGNOSTIC_COMPLETE" in text
    assert "RAW_OUTPERFORMS_CROSS_LR" in text
    assert "refusing stale source selection" in text


def test_queue_launches_reduced_airv8_exact_action_pair() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'DRM_ONLINE_TTT_RECORD="$SOURCE_RECORD"' in text
    assert 'DRM_MINIMUM_TTT_EXAMPLES="$MINIMUM_EXAMPLES"' in text
    assert "DRM_MAX_AIRV=8" in text
    assert "run_gh200_w2048_exact_augmented_action_rl.sh" in text
    assert "prior_102k" not in text
