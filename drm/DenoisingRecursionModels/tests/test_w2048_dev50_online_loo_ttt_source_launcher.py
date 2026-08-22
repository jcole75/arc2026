from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_dev50_online_loo_ttt_source.sh"


def test_online_loo_source_launcher_is_protocol_bounded() -> None:
    source = LAUNCHER.read_text()
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in source
    assert "--online-steps" in source
    assert source.count("--ema-rate 0.999") == 2
    assert "ema=false" not in source
    assert "ema=true" not in source
    assert "TARGET_EXAMPLES" in source and "100000" in source
    assert "cfg[\"epochs\"]==1" in source
    assert "dynamic_online_complete_group_leave_one_out" in source
    assert 'a["support_complete_puzzles"] is True' in source
    assert 'cfg["ema"] is True' in source
    assert 'a["ema"]["enabled"] is True' in source
    assert '"ema":True,"ema_rate"' in source
    assert "held_target_excluded_from_support_context\":True" in source
    assert '"task_shared_augmentation_components":["dihedral","color_permutation"]' in source
    assert '"pair_shared_augmentation_components":["input_output_translation"]' in source
    assert "augmentation_implementation_sha256" in source
    assert "test_augmentation_shares_d4_and_color_frame_within_each_task" in source
    assert "test_augmentation_uses_one_translation_for_each_input_output_pair" in source
    assert "tests/test_puzzle_augmentation.py" in source
    assert "stored_augmented_replay\":False" in source
    assert "query_labels_loaded_by_ttt\":False" in source
    assert "audit_ttt_data_separation.py" in source
    assert "validate_online_ttt_source.py" in source
    assert "tests/test_validate_online_ttt_source.py" in source
    assert 'x["train_rows"]==174 and x["test_query_rows"]==70' in source
    assert 'x["query_labels_loaded_by_adaptation"] is False' in source
    assert "arc15_hard100" not in source
    assert "arc2_full120" not in source


def test_online_loo_source_launcher_screens_capacity_before_formal_ttt() -> None:
    source = LAUNCHER.read_text()
    assert "32 48 64 80 96" in source
    assert "examples_per_second" in source
    assert "cuda_peak_reserved_gib" in source
    assert "selection_uses_labels\":False" in source
    assert source.index("batch_selection.json") < source.index("CHECKPOINT=\"")
    assert "recovered_from_log" in source
    assert "trap - ERR" in source
    assert "trap blocked ERR" in source
    assert "OutOfMemoryError" in source
    assert 'test -s "$out/OOM" && break' in source


def test_online_loo_source_launcher_retains_only_final_model() -> None:
    source = LAUNCHER.read_text()
    assert "ONLINE_LOO_TTT_SOURCE_TERMINAL" in source
    assert "POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" in source
    assert "training_state_step_*.pt" in source
    assert "torchinductor_cache" in source
    assert "CAPACITY_MODEL_CLEANUP_COMPLETE" in source
    assert source.index("CAPACITY_MODEL_CLEANUP_COMPLETE") < source.index(
        'CHECKPOINT="$RUN/checkpoints/step_$STEPS"'
    )
