from pathlib import Path


def test_vgrpo_variance_launcher_is_support_only_zero_update() -> None:
    script = (
        Path(__file__).parents[1]
        / "scripts"
        / "run_gh200_w2048_vgrpo_variance_diagnostic.sh"
    ).read_text(encoding="utf-8")
    assert "EXACT_ACTION_RL_TERMINAL" in script
    assert "arc15_hard20_arc2_holdout30_aug0" in script
    assert "--max-prompts 8" in script
    assert "--mc-samples 4" in script
    assert "--repeats 6" in script
    assert '--source-selection "$SOURCE_SELECTION"' in script
    assert 'x["optimizer_updates"]==0' in script
    assert 'x["query_labels_loaded"] is False' in script
    assert 'x["source_selection_uses_query_labels"] is True' in script
    assert 'x["paired_repeat_seeds_across_strategies"] is True' in script
    assert "evaluate_checkpoint.py" not in script
    assert "train_drm_rl.py --" not in script
