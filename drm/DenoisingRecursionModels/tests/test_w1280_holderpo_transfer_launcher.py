from pathlib import Path


def test_holderpo_transfer_preserves_winning_w2048_recipe() -> None:
    text = (Path(__file__).parents[1] / "scripts/run_gh200_w1280_holderpo_transfer.sh").read_text()
    required = {
        "DRM_RL_STEPS": "50",
        "DRM_RL_LR": "1e-6",
        "DRM_POLICY_EPOCHS": "4",
        "DRM_PROMPT_BATCH": "8",
        "DRM_AUGMENTATION_VIEWS": "2",
        "DRM_BOUNDARY_SELECTION": "uniform",
        "DRM_GENERALIZATION_COEF": "1",
        "DRM_GRADIENT_BOUNDARIES": "4",
        "DRM_SFT_COEF": "0.25",
        "DRM_POSITION_COEF": "1",
        "DRM_ENTROPY_COEF": "0.001",
        "DRM_EXACT_REWARD_MODE": "decoded",
        "DRM_HOLDER_P_START": "2",
        "DRM_HOLDER_P_END": "2",
    }
    for key, value in required.items():
        assert f"export {key}={value}" in text
    assert 'exec "$SCRIPT_DIR/run_gh200_w1280_gempo_full_transform.sh"' in text
