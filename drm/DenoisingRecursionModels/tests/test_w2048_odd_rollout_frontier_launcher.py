from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_odd_rollout_frontier.sh"


def test_odd_terminal_validation_binds_source_data_and_metrics() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'assert x["checkpoint"] == expected_checkpoint' in text
    assert 'assert x["checkpoint_sha256"] == sys.argv[3]' in text
    assert 'assert x["data_path"] == expected_data' in text
    assert 'assert row["checkpoint_sha256"] == sys.argv[3]' in text
    assert 'assert row["prompt_fingerprint"] == x["prompt_fingerprint"]' in text
    assert 'assert row["metrics"]["groups"] == 94' in text
    assert 'assert row["metrics"]["trajectories"] == 752' in text
    assert "math.isfinite(value)" in text


def test_odd_marker_is_written_only_after_terminal_validation() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    validation = text.index('assert x["checkpoint"] == expected_checkpoint')
    marker = text.index('touch "$RUN_ROOT/ODD_ROLLOUT_FRONTIER_COMPLETE"')
    assert validation < marker
