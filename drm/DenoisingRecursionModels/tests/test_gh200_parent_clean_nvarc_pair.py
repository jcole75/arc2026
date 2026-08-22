from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_parent_clean_nvarc_pair.sh"


def test_gh200_pair_is_gated_and_uses_a_new_matched_training_seed() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert 'while [[ ! -s "$FINALS/COMPLETE" ]]' in source
    assert 'clean["lineage_filter"]["enabled"] is True' in source
    assert 'clean["holdout_audit"]["canonical_overlap_count"] == 0' in source
    assert "DRM_TRAINING_SEED=2" in source
    assert "DRM_REPLICATION_ARMS=nvarc_v2" in source
    assert "DRM_REPLICATION_ARMS=nvarc_original" in source
    assert "arc2_holdout27_encoder_parent_clean_aug32_20260817" in source
