from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/run_gh200_w2048_mosc_cuda_smoke.sh"


def test_mosc_smoke_is_support_only_and_refuses_a_busy_gpu() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "nvidia-smi --query-compute-apps=pid" in text
    assert "exit 75" in text
    assert "evaluate_checkpoint.py" not in text
    assert "aug32" not in text
    assert "aug128" not in text


def test_mosc_smoke_pairs_revealed_and_zero_reveal_context() -> None:
    text = SCRIPT.read_text()
    assert "run_arm reveal --mosc-reveal-context" in text
    assert "run_arm mixed --mosc-reveal-context --mosc-mixed-context" in text
    assert "run_arm zero_reveal --no-mosc-reveal-context" in text
    assert "--steps 5" in text
    assert "[0, 1, 2, 3, 4]" in text
    assert "--position-coef 0" in text
    assert "--group-size 2" in text
    assert "--augmentation-views 2" in text


def test_mosc_smoke_validates_training_activity_and_resource_use() -> None:
    text = SCRIPT.read_text()
    for key in (
        "rl/reward",
        "train/grad_norm",
        "train/steps_per_second",
        "train/max_cuda_memory_allocated_gib",
        "rl/mosc_hidden_action_fraction",
        "rl/active_group_fraction",
    ):
        assert key in text
    assert "MOSC_CUDA_SMOKE_COMPLETE" in text
