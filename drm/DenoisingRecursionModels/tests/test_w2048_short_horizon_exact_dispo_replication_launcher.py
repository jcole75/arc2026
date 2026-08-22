from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_short_horizon_exact_dispo_replication.sh"


def test_replication_is_exposure_bounded_and_reduced_suite_only() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "SHORT_HORIZON_EMA_TERMINAL" in text
    assert "validate_short_horizon_ttt_source.py" in text
    assert "--minimum-examples 24000 --maximum-examples 27000" in text
    assert "DRM_SOURCE_CONTRACT=short_horizon" in text
    assert "DRM_MAX_AIRV=8" in text
    assert "DRM_INCLUDE_DISPO=1" in text
    assert "100000" not in text
    assert "hard100" not in text and "full120" not in text


def test_replication_discloses_selection_and_cleans_losers() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert '"selection_uses_query_labels":True' in text
    assert '"query_labels_loaded_by_ttt":False' in text
    assert '"stored_augmented_replay":False' in text
    assert '"combined"]["pass@2"]' in text
    assert "replication_summary.json" in text
    assert "replication_checkpoint_cleanup.json" in text
    assert "SHORT_HORIZON_EXACT_DISPO_REPLICATION_COMPLETE" in text


def test_replication_preserves_training_health_and_breaks_exact_ties_safely() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert '"training_health":grad_health' in text
    assert 'fraction_above_max_grad_norm' in text
    assert 'mean_grad_norm' in text
    assert 'r["tag"]=="ttt_source"' in text
    assert "exact tie: source, then lower clipping and mean gradient" in text
