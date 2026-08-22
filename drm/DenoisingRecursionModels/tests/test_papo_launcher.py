from pathlib import Path


def test_papo_launcher_is_a_matched_component_factorial() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/run_gh200_w2048_papo_factorial_rl.sh").read_text()

    assert "INFERENCE_BATCH_SCREEN_COMPLETE" in source
    assert "FULL_GPU_EVALUATIONS_COMPLETE" in source
    assert "flock -n 9" in source
    assert "ttt/source/step_6250" in source
    assert "source_ttt_examples=100000" in source
    assert "2x2 terminal control versus SPR only versus EHR only" in source
    assert "--optimizer adamw" in source
    assert "--learning-rate 1e-6" in source
    assert "--prompt-batch-size 8" in source
    assert "--group-size 4" in source
    assert "--augmentation-views 2" in source
    assert "--gradient-boundaries 4" in source
    assert "--papo-entropy-alpha 1" in source
    assert "--exact-reward-mode decoded" in source
    assert "--stepwise-credit-mode papo_one_shot" in source
    assert "train_arm terminal_control random_uniform_all 0" in source
    assert "train_arm spr_only random_uniform_all 1" in source
    assert "train_arm ehr_only papo_entropy_weighted 0" in source
    assert "train_arm papo_combined papo_entropy_weighted 1" in source
    assert "report all arms; no query-label winner promotion" in source
    assert "PAPO_FACTORIAL_COMPLETE" in source


def test_papo_launcher_fails_closed_on_lineage_activity_and_full_suite() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/run_gh200_w2048_papo_factorial_rl.sh").read_text()

    assert "audit_ttt_eval_lineage.py" in source
    assert "ttt_eval_lineage_audit.json" in source
    assert "audit_rl_training_activity.py" in source
    assert "activity_audit.json" in source
    assert "assert len(queries)==272" in source
    assert "'arc15_hard100':100,'arc2_full120':172" in source
    assert "len({row['task_name'] for row in queries})==220" in source
    assert "+evaluators.0.save_view_diagnostics=true" in source
    assert "refusing invalid existing PAPO metrics" in source


def test_papo_terminal_cleanup_preserves_evaluated_models() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/run_gh200_w2048_papo_factorial_rl.sh").read_text()

    assert "POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" in source
    assert "training_state_step_*.pt" in source
    assert 'test -s "$checkpoint"' in source
    assert source.index("POSTTRAIN_RECOVERY_CLEANUP_COMPLETE") < source.index(
        'touch "$RUN_ROOT/PAPO_FACTORIAL_COMPLETE"'
    )


def test_papo_launcher_cuda_smokes_before_formal_training() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/run_gh200_w2048_papo_factorial_rl.sh").read_text()

    assert "CUDA_SMOKE_COMPLETE" in source
    assert "cuda_throughput_preflight.json" in source
    assert "--steps 1 --prompt-batch-size 2 --group-size 2" in source
    assert "--gradient-boundaries 2" in source
    assert "train/max_cuda_memory_reserved_gib" in source
    assert "reserved<95" in source


def test_papo_trainer_manifest_labels_the_global_ehr_approximation() -> None:
    trainer = (Path(__file__).resolve().parents[1] / "train_drm_rl.py").read_text()

    assert '"papo_entropy_weighted"' in trainer
    assert '"papo_one_shot"' in trainer
    assert "one_batch_shared_boundary_subset_not_per_rollout" in trainer
    assert "batch_shared_EHR_approximation" in trainer
