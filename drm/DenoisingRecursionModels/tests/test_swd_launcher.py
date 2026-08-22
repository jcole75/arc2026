from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_swd_support_screen.sh"


def test_swd_launcher_is_support_first_and_equal_call() -> None:
    source = LAUNCHER.read_text()
    assert "depth16_views8_aug7" in source
    assert "arch.diffusion_num_inference_steps=16" in source
    assert '"evaluators.0.pass_Ks=[1,2,4,8]"' in source
    assert "model_calls_per_output\": 128" in source
    assert source.index("evaluate_swd support") < source.index("SUPPORT_SELECTION_FROZEN")
    assert source.index("SUPPORT_SELECTION_FROZEN") < source.index("evaluate_swd query")


def test_swd_launcher_has_zero_penalty_control_and_label_safe_gate() -> None:
    source = LAUNCHER.read_text()
    assert "for penalty in 0 1 2.5 5 10" in source
    assert "selection_uses_query_labels\": False" in source
    assert "support_pass1_or_pass2_gain_vs_lambda0" in source
    assert "correct_commit_kl_below_incorrect" in source
    assert "pre_query_selection_sha256" in source
