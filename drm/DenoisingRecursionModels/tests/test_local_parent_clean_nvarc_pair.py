from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_local_parent_clean_nvarc_pair.sh"


def test_parent_clean_pair_waits_for_clean_data_and_v2_control() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert 'manifest["requested_support_pairs"] == 32768' in source
    assert 'manifest["lineage_filter"]["enabled"] is True' in source
    assert 'manifest["holdout_audit"]["canonical_overlap_count"] == 0' in source
    assert 'while [[ ! -s "$V2_RUN/COMPLETE" ]]' in source
    assert "DRM_TRAINING_SEED=1" in source
    assert "arc2_holdout27_encoder_parent_clean_aug32_20260817" in source
    assert 'V2_CLEAN_METRICS="$V2_CLEAN_RESULTS/step_3500/metrics.json"' in source
    assert '"$V2_CHECKPOINT"' in source
    assert '"evaluation_task_count"' in source
