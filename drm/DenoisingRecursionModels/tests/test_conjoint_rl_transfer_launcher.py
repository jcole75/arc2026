from pathlib import Path


def test_conjoint_rl_transfer_launcher_is_matched_and_serialized() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_conjoint_rl_transfer_factorial.sh"
    ).read_text(encoding="utf-8")

    assert "REMEDI_CONFIDENCE_COMPLETE" not in launcher
    assert "STRICT_IDENTITY_PRETTT_EVAL_COMPLETE" in launcher
    assert "drm_w2048_strict_identity_prettt_full_eval_20260810" in launcher
    assert "recommended_inference_batch" in launcher
    assert 'global_batch_size="$EVAL_BATCH"' in launcher
    assert "select_conjoint_rl_transfer_sources.py" in launcher
    assert launcher.count("--steps \"$RL_STEP\"") == 1
    assert "RL_STEP=125" in launcher
    assert "--optimizer adamw" in launcher
    assert "--learning-rate 1e-6" in launcher
    assert "--prompt-batch-size 8" in launcher
    assert "--group-size 4" in launcher
    assert "--augmentation-views 2" in launcher
    assert "--local-advantage-coef 1.0" in launcher
    assert "--generalization-advantage-coef 1.0" in launcher
    assert "--sft-coef 0.25" in launcher
    assert "trained_keys==source_keys" in launcher
    assert "torch.equal(trained_state[key],source_state[key])" in launcher
    assert "query-label-free; both sources always retained" in launcher
    assert "query_labels_loaded_by_adaptation" in launcher
    assert "audit['train_rows']==758" in launcher
    assert "analyze_conjoint_rl_interaction.py" in launcher
    assert "analyze_heterogeneous_arc_ensemble.py" in launcher
    assert "materialize_arc_topk_ensemble.py" in launcher
    assert "ensemble_interaction_summary.json" in launcher
    assert "prespecified label-blind equal_source_vote_nonempty" in launcher
    assert "retained_top2_union_oracle" in launcher
    assert "SOURCE_REFERENCE=" in launcher
    assert "CLEAN_REFERENCE=" in launcher
    assert "frozen_reference_no_rl" in launcher
    assert "frozen_reference_rl_minus_no_rl" in launcher
    assert "source+clean-conjoint held fixed" in launcher
    assert "assert len(queries)==272 and len(submission)==220" in launcher
    assert "'arc2_full120':172" in launcher
    assert "'arc2_full120':120" in launcher
    assert "{query['task_name'] for query in queries}==set(submission)" in launcher
    assert "--control-no-rl" in launcher
    assert "--conjoint-no-rl" in launcher
    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher

    next_launcher = (
        root / "scripts" / "run_gh200_w2048_denoising_progress_rl.sh"
    ).read_text(encoding="utf-8")
    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in next_launcher
    assert "EARLY_STEP_FOCUS_RL_COMPLETE" in next_launcher
    assert "waiting for early-step-focus RL ablation" in next_launcher


def test_conjoint_rl_trainer_has_clean_sft_bridge() -> None:
    trainer = (
        Path(__file__).resolve().parents[1] / "train_drm_rl.py"
    ).read_text(encoding="utf-8")

    assert "def _clean_input_denoising_training_batch(" in trainer
    assert '"input_corruption_mask": torch.zeros_like' in trainer
    assert '"input_denoising_aux_scale": torch.zeros' in trainer
    assert '"input_denoising_effective_clean_probability": torch.ones' in trainer
    assert "training_batch = _clean_input_denoising_training_batch(" in trainer
    assert "parameter.requires_grad_(False)" in trainer
