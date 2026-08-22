from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_sweep_passes_the_nfs_codet5_model_to_pretraining() -> None:
    text = (ROOT / "scripts/run_gh200_w1280_hybrid_pretrain_sweep.sh").read_text()

    assert 'MODEL="${DRM_CODET5_LARGE_MODEL_PATH:-$BASE/models/codet5_large_20260815}"' in text
    assert '"arch.support_codet5_model_path=$MODEL"' in text
    assert 'checkpoint_path="$arm_root/scratch_checkpoints"' in text
    assert "checkpoint_path=null" not in text
    assert 'BENCH_STEPS="${DRM_BENCH_STEPS:-10}"' in text
    assert 'LR_SWEEP_STEPS="${DRM_LR_SWEEP_STEPS:-100}"' in text
    assert 'BATCH_CONFIRM_EXAMPLES="${DRM_BATCH_CONFIRM_EXAMPLES:-9600}"' in text
    assert "examples_per_second" in text
    assert "confirmation_batches" in text
    assert 'row["peak_reserved_gib"] <= 80.0' in text
    assert '"headroom_floor_gib": 16.0' in text
    assert 'ENCODER_MICROBATCH="${DRM_SUPPORT_ENCODER_MICROBATCH:-16}"' in text
    assert '"arch.support_codet5_encoder_microbatch_size=$ENCODER_MICROBATCH"' in text
    assert "second_pass_example_budget = 1600000 * 128" in text
    assert "data_sampling_weight_unit=example" in text


def test_long_run_is_research_gated_and_uses_the_w1280_recipe() -> None:
    text = (ROOT / "scripts/run_gh200_w1280_hybrid_forge_pretraining.sh").read_text()

    assert 'RESEARCH_GATE="${DRM_RESEARCH_GATE:-$SWEEP/HYBRID_RESEARCH_COMPLETE}"' in text
    assert 'while [[ ! -s "$RESEARCH_GATE" ]]' in text
    assert '"selected_architecture": "codet5_large_edit"' in text
    assert '"concept_forge_example_weight": 0.10' in text
    assert 'replication.get("status") != "complete"' in text
    assert 'metrics_path.is_file()' in text
    assert '"arch.support_codet5_model_path=$MODEL"' in text
    assert '"arch.support_codet5_encoder_microbatch_size=$ENCODER_MICROBATCH"' in text
    assert 'checkpoint_interval_steps=25000' in text
    assert 'lr_schedule_offset_step="$START_STEP"' in text
    assert 'data_sampling_weight_unit=example' in text
    assert "drm_w2048" not in text


def test_concept_forge_recovery_records_the_actual_evaluation_batch() -> None:
    text = (
        ROOT / "scripts/recover_local_concept_forge_data_experiment.sh"
    ).read_text()

    assert 'EVAL_BATCH="${DRM_EVAL_BATCH:-16}"' in text
    assert (
        '"$PY" - "$RUN/evaluation_recovery_manifest.json" "$ROOT" '
        '"$EVAL_BATCH"'
    ) in text
    assert '"$PY" - "$RUN" "$STEPS" "$EVAL_BATCH"' in text
    assert '"recovery_evaluation_batch": evaluation_batch' in text
    assert '"evaluation_recovery_batch": evaluation_batch' in text
    assert '"recovery_evaluation_batch": 8' not in text
    assert '"evaluation_recovery_batch": 8' not in text


def test_gh200_forge50_replication_preserves_the_local_protocol() -> None:
    text = (
        ROOT / "scripts/run_gh200_w1280_codet5_small_forge50_replication.sh"
    ).read_text()

    assert 'while [[ ! -s "$SWEEP/COMPLETE" ]]' in text
    assert "SOURCE_SHA256=515cc6ef6fce150fc1e08f6892b82b2641bf967fcb778f62e00ca75eaf590c97" in text
    assert 'sha256sum --check --quiet input_contract.sha256' in text
    assert "validated {len(required)} immutable training source files" in text
    assert "FORGE50_TREE_SHA256=a39aa4019eb69f619a1d463e3dc969fe67548e1751e7d1e44ce07c7611da0aa6" in text
    assert '"query_labels_used_for_training_or_selection": False' in text
    assert '"optimizer_batch": int(os.environ["BATCH"]) * int(os.environ["GRAD_ACCUM"])' in text
    assert "STEPS=3500" in text
    assert "BATCH=16" in text
    assert "GRAD_ACCUM=2" in text
    assert "EVAL_BATCH=16" in text
    assert '--gradient-accumulation-steps "$GRAD_ACCUM"' in text
    assert 'global_batch_size="$BATCH" seed=0' in text
    assert "optimizer=adam_atan2 lr=6e-5 lr_warmup_steps=500" in text
    assert "weight_decay=0.1" in text
    assert 'query_labels_used_for_training_or_selection": False' in text
