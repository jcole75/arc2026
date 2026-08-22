from pathlib import Path


def test_exact_action_consolidation_waits_for_all_terminal_audits() -> None:
    script = (
        Path(__file__).parents[1]
        / "scripts"
        / "monitor_w2048_exact_action_consolidation.sh"
    ).read_text(encoding="utf-8")
    assert "EXACT_ACTION_RL_TERMINAL" in script
    assert "EXACT_REPLAY_GUARD_COMPLETE" in script
    assert "postselection_checkpoint_cleanup.json" in script
    assert "consolidate_w2048_exact_action_results.py" in script
    assert "EXACT_ACTION_CONSOLIDATION_COMPLETE" in script
