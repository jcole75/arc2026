#!/usr/bin/env bash
set -euo pipefail

# Second anti-collapse iteration: let the learned router correlate routes with
# examples and recurrent steps, while a loss-free bias controls actual hard
# utilization. This avoids both expert starvation and random-route redundancy.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BASE_GROUP="local_arc1_easy_w256_cooperative_r2lm_6k_20260721"

export DRM_GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_hardbalanced6k_20260721}"
export DRM_GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$DRM_GROUP_ID}"
export DRM_CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$ROOT_DIR/checkpoints/$DRM_GROUP_ID}"
export DRM_SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/$BASE_GROUP/sources}"
export DRM_CONFIG_NAME=cfg_local_arc1_easy_support_w256_cooperative_r2lm_balanced_learned_eval
export DRM_ROUTED_TRAINING_STRATEGY=balanced_learned
export DRM_TOURNAMENT_INTERVAL="${DRM_TOURNAMENT_INTERVAL:-64}"
export DRM_TOURNAMENT_BATCH_SIZE="${DRM_TOURNAMENT_BATCH_SIZE:-8}"
export DRM_WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
export DRM_WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-cooperative-r2lm-w256-hard-balanced-router-arc1easy-6k}"
export DRM_WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-coopr2lmhardbalw256arc1easy6k20260721}"

exec "$ROOT_DIR/scripts/run_local_arc1_easy_w256_cooperative_r2lm_6k.sh"
