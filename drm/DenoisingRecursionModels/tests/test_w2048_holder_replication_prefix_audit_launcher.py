from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "scripts/run_w2048_holder_replication_prefix_audit_when_complete.sh"
)


def test_prefix_audit_waits_for_complete_replication_and_uses_no_gpu() -> None:
    text = SCRIPT.read_text()
    assert "HOLDER_STATIC_REPLICATION_TERMINAL" in text
    assert "CUDA_VISIBLE_DEVICES=\"\"" in text
    assert "evaluate_checkpoint.py" not in text


def test_prefix_audit_replays_max_budget_and_compares_standalone_airv32() -> None:
    text = SCRIPT.read_text()
    assert "replay_arc_airv_prefixes.py" in text
    assert "--prefix-budgets 32 128" in text
    assert "view_diagnostics.json" in text
    assert "candidate_diagnostics.json" in text
    assert "audit_airv_prefix_consistency.py" in text
    assert "--standalone-metrics" in text
    assert "--standalone-data" in text
    assert "--maximum-data" in text
    assert "HOLDER_AIRV_PREFIX_CONSISTENCY_COMPLETE" in text
