from pathlib import Path


def test_token_exact_small_screen_is_matched_and_uniquely_queued() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_token_exact_small_conflict_screen.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher
    assert "matched_control" in launcher
    assert "token005 0.05 0 1 1" in launcher
    assert "token010 0.10 0 1 1" in launcher
    assert "token010_gate098 0.10 0.98 1 1" in launcher
    assert "token010_anneal 0.10 0 0.5 0.8" in launcher
    assert "--token-exact-min-cell-accuracy" in launcher
    assert "--token-exact-anneal-start-fraction" in launcher
    assert "--token-exact-anneal-end-fraction" in launcher
    assert "augmentation-views 2" in launcher
    assert "--optimizer adamw --learning-rate 1e-6" in launcher
    assert "--steps \"$RL_STEP\"" in launcher
    assert "arc15_hard100" in launcher and "arc2_full120" in launcher
    assert "dynamic online complete augmentation" in launcher
    monitor = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "monitor_gh200_w2048_token_exact_small_conflict_queue.sh"
    ).read_text(encoding="utf-8")
    assert "SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE" in monitor
    assert "while nvidia-smi --query-compute-apps=pid" in monitor
    assert "flock -n 9" in monitor
    assert "run_gh200_w2048_token_exact_small_conflict_screen.sh" in monitor


def test_token_exact_small_screen_records_credit_diagnostics() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_token_exact_small_conflict_screen.sh"
    ).read_text(encoding="utf-8")

    assert "local/global advantage cosine and sign agreement/conflict" in launcher
    assert "token_exact_min_cell_accuracy" in launcher
    assert "token_exact_coef" in launcher
    assert "query_labels_used_for_training':False" in launcher
    assert "TOKEN_EXACT_SMALL_CONFLICT_COMPLETE" in launcher
