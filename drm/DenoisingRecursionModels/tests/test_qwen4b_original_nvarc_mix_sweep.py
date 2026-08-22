from scripts.run_qwen4b_original_nvarc_mix_sweep import ARMS


def test_mix_screen_preserves_total_weights() -> None:
    for original, rebuilt in ARMS.values():
        assert abs(original + rebuilt - 0.72) < 1e-12
        assert abs(original + rebuilt + 0.135 + 0.045 + 0.100 - 1.0) < 1e-12


def test_qwen_arm_preserves_original_to_rebuilt_ratio() -> None:
    original, rebuilt = ARMS["qwen70_20"]
    assert abs(original / rebuilt - 3.5) < 1e-12
