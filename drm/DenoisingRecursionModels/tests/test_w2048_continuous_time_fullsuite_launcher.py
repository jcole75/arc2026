from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_continuous_time_rtg_fullsuite.sh"


def test_continuous_time_fullsuite_launcher_has_matched_lineage_and_safe_gate() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug128_seed20260808" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "--continuous-time-rtg-coef 1" in text
    assert "--gradient-boundary-selection random_uniform_all" in text
    assert "--policy-epochs 1" in text
    assert "for candidate in 4 8 12" in text
    assert "for candidate in 1 2 4" in text
    assert "--gradient-boundaries 16" in text
    assert "full_boundary_reference" in text
    assert "subsampling_speedup_at_selected_points" in text
    assert 'selection_uses_reward_metrics":False' in text
    assert "MILESTONES=(25 50 125 200)" in text
    assert "CONTINUOUS_TIME_FULLSUITE_TERMINAL" in text
    assert "arc2_holdout30" not in text
    assert 'x["source_checkpoint"]==sys.argv[2]' in text
    assert 'x["source_sha256"]==sys.argv[3]' in text
    assert "TEMPORARY_CHECKPOINTS_CLEANED" in text
    assert "UNSELECTED_CHECKPOINTS_CLEANED" in text
    assert 'Path(x["checkpoint"])==checkpoint' in text
    assert "refusing invalid existing continuous-time metrics" in text


def test_continuous_time_fullsuite_launcher_is_serialized_after_current_queue() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "IGPO_DIAGNOSTIC_COMPLETE" in text
    assert 'DRM_PREFLIGHT_ONLY:-0' in text
    assert "waiting for corrected full-suite queue" in text
    assert "flock -n 9" in text
    assert "source_selection=label-informed mechanistic source" in text
