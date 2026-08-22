from pathlib import Path


def test_exact_action_replay_guard_is_fail_fast() -> None:
    script = (
        Path(__file__).parents[1]
        / "scripts"
        / "monitor_exact_action_replay_guard.sh"
    ).read_text(encoding="utf-8")
    assert "exact_augmented exact_augmented_dispo" in script
    assert 'DRM_REPLAY_TOLERANCE:-0.001' in script
    assert 'row["rl/exact_augmented_behavior_delta_abs"]' in script
    assert 'tmux send-keys -t "$TRAIN_SESSION" C-c' in script
    assert "EXACT_REPLAY_GUARD_FAILED.json" in script
    assert "EXACT_REPLAY_GUARD_COMPLETE" in script
