from pathlib import Path


def test_self_rewarding_smc_launcher_is_serialized_and_equal_call() -> None:
    source = (
        Path(__file__).parents[1]
        / "scripts"
        / "run_local_w2048_self_rewarding_smc.sh"
    ).read_text(encoding="utf-8")
    assert "THREE_PATH_UNCERTAINTY_COMPLETE" in source
    assert "arc2_holdout30_aug0_seed626262" in source
    assert "drm_w2048_step1600k_dynamic_eval_20260808/checkpoints/all_config.yaml" in source
    assert "--max-prompts 94" in source
    assert 'PROMPT_BATCH="${DRM_PROMPT_BATCH:-47}"' in source
    assert "--particles 4" in source
    assert "--rollout-inference-steps 16" in source
    assert "--resample-boundaries 4,8,12" in source
    assert 'summary["equal_model_row_forward_calls"] is True' in source
    assert "94 * 4 * 16" in source
    assert "query_labels_loaded" in source
    assert "optimizer_updates" in source
