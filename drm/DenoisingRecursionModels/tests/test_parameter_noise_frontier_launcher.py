from pathlib import Path


LAUNCHER = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_gh200_w2048_parameter_noise_frontier.sh"
)


def test_parameter_noise_frontier_launcher_is_frozen_support_only_and_serial() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "MDP_MULTITEMPERATURE_FRONTIER_COMPLETE" in text
    assert "PARAMETER_NOISE_FRONTIER_COMPLETE" in text
    assert "input_denoising_lite_annealed_aux" in text
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "query_labels_loaded=false" in text
    assert "model_updates=0" in text
    assert "dynamic_online_complete_augmentations=true" in text
    assert "--arm clean:0:all" in text
    assert "--arm all3e4:3e-4:all" in text
    assert "--arm all1e3:1e-3:all" in text
    assert "--arm all3e3:3e-3:all" in text
    assert "--arm mlp3e4:3e-4:mlp" in text
    assert "--arm mlp1e3:1e-3:mlp" in text
    assert "--arm mlp3e3:3e-3:mlp" in text
    assert "tests/test_parameter_noise_frontier.py" in text
    assert "while nvidia-smi" in text
    assert "for candidate in 16 32 48" in text
    assert "prompts_per_second" in text
    assert "peak_cuda_memory_bytes" in text
    assert "minimum_memory_headroom_fraction" in text
    assert "selection_uses_reward_metrics':False" in text
    assert "formal_training_status=not authorized" in text
