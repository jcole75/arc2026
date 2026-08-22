from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_holderpo_geometric_replication.sh"


def test_geometric_replication_is_matched_and_serialized() -> None:
    text = LAUNCHER.read_text()
    assert "HOLDER_TWO_STAGE_TERMINAL" in text
    assert "DRM_ORIGINAL_HOLDER_ARM=geometric_p0" in text
    assert "DRM_HOLDER_P=0" in text
    assert "DRM_REPLICATION_SEED=820181" in text
    assert "HOLDER_GEOMETRIC_REPLICATION_BASE_COMPLETE" in text
    assert "HOLDER_GEOMETRIC_REPLICATION_TERMINAL" in text
    assert "factorial_launcher.lock" in text
    assert "FACTORIAL_BLOCKED" in text
    assert "geometric_vs_static_seed820181_airv$views.json" in text
    assert "--paired-samples 100000" in text
    assert 'paired_pids+=("$!")' in text
    assert 'for pid in "${paired_pids[@]}"; do wait "$pid"; done' in text


def test_geometric_replication_builds_full_factorial_and_cleans_safely() -> None:
    text = LAUNCHER.read_text()
    assert "analyze_holder_seed_factorial.py" in text
    assert '--original-run "$ORIGINAL_RUN"' in text
    assert '--static-replication-run "$STATIC_REPLICATION_RUN"' in text
    assert '--geometric-replication-run "$RUN_ROOT"' in text
    assert "matched_holder_factorial.json" in text
    assert "replay_arc_airv_prefixes.py" in text
    assert "audit_airv_prefix_consistency.py" in text
    assert "training_state_step_*.pt" in text
    assert 'test -s "$RUN_ROOT/arm/step_50"' in text
    assert text.index("POSTTRAIN_RECOVERY_CLEANUP_COMPLETE") < text.index(
        'touch "$RUN_ROOT/HOLDER_GEOMETRIC_REPLICATION_TERMINAL"'
    )
