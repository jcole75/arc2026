#!/usr/bin/env bash
set -Eeuo pipefail

# Two-source transfer of the strongest prior full-suite DRM RL recipe:
# static HolderPO p=+2 with the exact W2048 optimizer/objective settings.
: "${DRM_SOURCE_SEED:?set DRM_SOURCE_SEED to 0 or 1}"
: "${DRM_RL_SEED:?set DRM_RL_SEED}"
: "${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"

export DRM_RL_STEPS=50
export DRM_RL_LR=1e-6
export DRM_POLICY_EPOCHS=4
export DRM_CHECKPOINT_INTERVAL=50
export DRM_CHECKPOINT_KEEP=1
export DRM_EVAL_STEPS=50
export DRM_PROMPT_BATCH=8
export DRM_AUGMENTATION_VIEWS=2
export DRM_AUGMENTATION_VIEW_MODE=full
export DRM_BOUNDARY_SELECTION=uniform
export DRM_VIEW_CREDIT_MODE=generalized
export DRM_GENERALIZATION_COEF=1
export DRM_TOKEN_OBJECTIVE=reinforce
export DRM_GRADIENT_BOUNDARIES=4
export DRM_SFT_COEF=0.25
export DRM_POSITION_COEF=1
export DRM_ENTROPY_COEF=0.001
export DRM_EXACT_REWARD_MODE=decoded
export DRM_HOLDER_P_START=2
export DRM_HOLDER_P_END=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_gh200_w1280_gempo_full_transform.sh"
