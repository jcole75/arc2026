#!/usr/bin/env bash
set -euo pipefail

# Matched anti-collapse control for cooperative R²LM. The expert-pair route
# used by the model is sampled uniformly throughout training, while the router
# is still optimized by soft balance and periodic counterfactual tournaments.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BASE_GROUP="local_arc1_easy_w256_cooperative_r2lm_6k_20260721"

export DRM_GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_balanced6k_20260721}"
export DRM_GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$DRM_GROUP_ID}"
export DRM_CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$DRM_GROUP_ID}"
# Reuse the exact seed-42 step-zero weights from the learned-routing arm.
export DRM_SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/$BASE_GROUP/sources}"
export DRM_ROUTED_TRAINING_STRATEGY=random
export DRM_WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
export DRM_WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-cooperative-r2lm-w256-balanced-routes-arc1easy-6k}"
export DRM_WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-coopr2lmbalw256arc1easy6k20260721}"

exec "$ROOT_DIR/scripts/run_local_arc1_easy_w256_cooperative_r2lm_6k.sh"
