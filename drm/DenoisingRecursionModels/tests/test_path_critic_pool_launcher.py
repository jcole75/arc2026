from pathlib import Path


def test_pool_launcher_is_serialized_smoked_and_support_only() -> None:
    launcher = Path(
        "scripts/run_gh200_w2048_path_critic_pool_screen.sh"
    ).read_text()

    assert "HIERARCHICAL_REWARD_COMPLETE" in launcher
    assert "while nvidia-smi --query-compute-apps=pid" in launcher
    assert "test_path_critic_pool_screen.py" in launcher
    assert "CUDA_SMOKE_COMPLETE" in launcher
    assert "--steps 1" in launcher
    assert "--steps 200" in launcher
    assert "--inner-prompts 64 --outer-prompts 64" in launcher
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in launcher
    assert "aug32" not in launcher
    assert "evaluate_checkpoint.py" not in launcher
    assert "--wandb-mode online" in launcher
    assert "PATH_CRITIC_POOL_SCREEN_COMPLETE" in launcher
