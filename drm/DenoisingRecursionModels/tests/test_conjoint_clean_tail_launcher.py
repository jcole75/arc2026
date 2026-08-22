from pathlib import Path


def _launcher() -> str:
    return (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint_clean_tail_screen.sh"
    ).read_text(encoding="utf-8")


def test_clean_tail_screen_is_a_matched_four_arm_dev50_ablation() -> None:
    launcher = _launcher()
    for arm, end in (
        ("tail20", "0.80"),
        ("tail10", "0.90"),
        ("tail05", "0.95"),
        ("tail00", "1.00"),
    ):
        assert f"[{arm}]={end}" in launcher
    assert "arch.input_denoising_anneal_start_fraction=0.5" in launcher
    assert 'arch.input_denoising_anneal_end_fraction="$end_fraction"' in launcher
    assert "global_batch_size=\"$TTT_BATCH\"" in launcher
    assert "TTT_STEPS=6250" in launcher and "TTT_BATCH=16" in launcher
    assert "lr=3e-5" in launcher and "lr_warmup_steps=400" in launcher
    assert "optimizer=adam_atan2" in launcher
    for augmentation in ("dihedral", "color", "translate"):
        assert f"augment_{augmentation}=true" in launcher
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in launcher
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in launcher
    assert 'assert len(submission) == 50' in launcher
    assert 'len(diagnostics["queries"]) == 70' in launcher
    assert '"arc15_hard20": 20' in launcher
    assert '"arc2_holdout30": 50' in launcher
    assert '"selection": None' in launcher
    assert '"query_labels_used_for_training_or_arm_selection": False' in launcher


def test_clean_tail_screen_reuses_exact_ten_percent_arm_and_audits_endpoints() -> None:
    launcher = _launcher()
    assert "input_denoising_lite_annealed_aux/step_$TTT_STEPS" in launcher
    assert "input_denoising_lite_annealed_aux/finetune_report.json" in launcher
    assert "annealed_practical_reference/airv32" in launcher
    assert "drm_w2048_conjoint_noaux_topd_source_teacher_20260810" in launcher
    assert "predecessor complete; waiting for its CUDA context to exit" in launcher
    assert "audit_finetune_input_denoising_endpoint.py" in launcher
    assert '--expected-step "$TTT_STEPS"' in launcher
    assert "input_denoising_anneal_scale" in launcher
    assert 'assert checks[arm]["scale_at_end"] == 0.0' in launcher
    assert "inference_input_denoising" in launcher


def test_clean_tail_launcher_is_serializable_and_uses_measured_eval_batch() -> None:
    launcher = _launcher()
    assert 'WAIT_MARKER="${DRM_WAIT_MARKER:-}"' in launcher
    assert 'waiting for serialized predecessor: $WAIT_MARKER' in launcher
    assert "drm_w2048_inference_batch_screen_20260810" in launcher
    assert '"recommended_inference_batch"' in launcher
    assert 'flock -n 9' in launcher
    assert "CONJOINT_CLEAN_TAIL_SCREEN_COMPLETE" in launcher
