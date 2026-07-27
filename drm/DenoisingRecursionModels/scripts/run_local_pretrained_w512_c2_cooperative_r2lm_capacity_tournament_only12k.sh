#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ROOT_DIR
export DRM_GROUP_ID="${DRM_GROUP_ID:-local_pretrained_w512_c2_cooperative_r2lm_capacity_tournament_only12k_20260722}"
export DRM_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w512_c2_cooperative_r2lm_capacity_tournament_only_eval}"
export DRM_ROUTED_TRAINING_STRATEGY="capacity_learned"
export DRM_TOURNAMENT_INTERVAL="32"
export DRM_TOURNAMENT_BATCH_SIZE="8"
export DRM_TOURNAMENT_TARGET_MODE="winner_smoothed"
export DRM_WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-pretrained-w512-c2-cooperative-capacity-tournament-only-12k}"
export DRM_WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-prew512c2coopcapto12k20260722}"

exec "$ROOT_DIR/scripts/run_local_pretrained_w512_c2_cooperative_r2lm_12k.sh"
