#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ROOT_DIR
export DRM_GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_group_capacity_balanced_centered_route_normalized_margin_replay_tournament6k_20260722}"
export DRM_SOURCE_ROOT="${DRM_SOURCE_ROOT:-$ROOT_DIR/checkpoints/local_arc1_easy_w256_cooperative_r2lm_6k_20260721/sources}"
export DRM_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w256_cooperative_r2lm_group_capacity_balanced_centered_margin_replay_tournament_eval}"
export DRM_ROUTED_TRAINING_STRATEGY="group_capacity_learned"
export DRM_TOURNAMENT_INTERVAL="${DRM_TOURNAMENT_INTERVAL:-16}"
export DRM_TOURNAMENT_BATCH_SIZE="8"
export DRM_RESUME_FROM="${DRM_RESUME_FROM:-$ROOT_DIR/checkpoints/local_arc1_easy_w256_cooperative_r2lm_group_capacity_centered_tournament6k_20260721/adapted/cooperative/training_state_step_1000.pt}"
export DRM_WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-cooperative-r2lm-w256-group-capacity-balanced-centered-margin-replay-tournament-arc1easy-6k}"
export DRM_WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-coopr2lmgcapbalcentmarginreplayw256arc1easy6k20260722}"

exec "$ROOT_DIR/scripts/run_local_arc1_easy_w256_cooperative_r2lm_6k.sh"
