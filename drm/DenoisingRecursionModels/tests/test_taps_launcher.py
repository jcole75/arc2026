from pathlib import Path


def test_taps_launcher_is_support_gated_call_matched_and_not_live_waiter() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_taps_support_screen.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_50K_FULL_EVAL_COMPLETE" in launcher
    assert "while ! test" not in launcher
    assert "depth 16 x AIRV 8 = 128" in launcher
    assert "for scale in 0 0.1 0.2 0.3" in launcher
    assert "matched_control input_denoising_lite_annealed_aux" in launcher
    assert "arch.diffusion_inference_time_annealed_perturbation=true" in launcher
    assert "arch.diffusion_inference_taps_mixing_coefficient=0.9" in launcher
    assert "arch.diffusion_inference_taps_start_remaining_fraction=0.9" in launcher
    assert "arch.diffusion_inference_taps_end_remaining_fraction=0.3" in launcher
    assert "arch.diffusion_inference_taps_schedule=cosine" in launcher
    assert "selection_uses_query_labels':False" in launcher
    assert "no_source_arm_support_pass8_loss_vs_scale0" in launcher
    assert "mean_support_pass1_or_pass2_gain_vs_scale0" in launcher
    assert "SUPPORT_SELECTION_FROZEN" in launcher
    assert "TAPS_SUPPORT_SCREEN_COMPLETE" in launcher
