from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "finalize_codet5_winner_pipeline.sh"


def test_pipeline_waits_for_all_clean_evidence_before_pretraining() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert 'wait_local "$LOCAL_V2/parent_clean27_rescore.json"' in source
    assert 'wait_local "$LOCAL_ORIGINAL/COMPLETE"' in source
    assert 'wait_remote "$FINALS/COMPLETE"' in source
    assert 'wait_remote "$REMOTE_V2/COMPLETE"' in source
    assert 'wait_remote "$REMOTE_ORIGINAL/COMPLETE"' in source
    assert "render_codet5_compute_match_results.py" in source
    assert "codet5_compute_matched_results_20260817.md" in source
    assert "select_parent_clean_nvarc_mix.py" in source
    assert "render_parent_clean_nvarc_results.py" in source
    assert 'if [[ "$promoted" == "1" ]]' in source
    assert "resume_optimizer_allow_appended_params" not in source
    assert "run_codet5_compute_winner_pretraining.py" in source
    assert "explicit_single_scale_risk_exception" in source
