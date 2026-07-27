#!/usr/bin/env bash
set -euo pipefail

# Start from the proven 12k-adapted dense w512/c2 model (16/24 pass@32 within
# the speed gate), then spend a smaller fresh stage only on full-rank expert
# diversification and routing.  This preserves a strong zero-step function
# and makes the first useful question whether routes add coverage.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ROOT_DIR
export DRM_GROUP_ID="${DRM_GROUP_ID:-local_postttt_w512_c2_full3_r2lm_route_normalized6k_20260722}"
export DRM_SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_gh200_w512_pretrain20k_ttt12k_recurrence_airv32_20260720/adapted/w512_c2/step_12000}"
export DRM_TRAIN_STEPS="${DRM_TRAIN_STEPS:-6000}"
export DRM_MID_STEP="${DRM_MID_STEP:-3000}"
export DRM_WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-postttt-w512-c2-full3-r2lm-route-normalized-6k}"
export DRM_WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-postw512c2full3r2lmroutenorm6k20260722}"

exec "$ROOT_DIR/scripts/run_local_pretrained_w512_c2_full3_r2lm_route_normalized12k.sh"
