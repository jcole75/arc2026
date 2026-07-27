#!/usr/bin/env bash
set -euo pipefail

# Fast first gate for the post-TTT full-expert idea.  The dense source already
# solves 16/24 at AIRV-32, so 3k fresh specialization updates are enough to ask
# whether three cloned full-rank experts add coverage before funding 6k.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ROOT_DIR
export DRM_GROUP_ID="${DRM_GROUP_ID:-local_postttt_w512_c2_full3_r2lm_route_normalized3k_20260722}"
export DRM_SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_gh200_w512_pretrain20k_ttt12k_recurrence_airv32_20260720/adapted/w512_c2/step_12000}"
export DRM_TRAIN_STEPS="${DRM_TRAIN_STEPS:-3000}"
export DRM_MID_STEP="${DRM_MID_STEP:-1500}"
export DRM_TRAIN_BATCH_SIZE="${DRM_TRAIN_BATCH_SIZE:-112}"
export DRM_EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-128}"
export DRM_TRAIN_LR="${DRM_TRAIN_LR:-0.0001}"
export DRM_LR_WARMUP_STEPS="${DRM_LR_WARMUP_STEPS:-500}"
export DRM_WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-postttt-w512-c2-full3-r2lm-route-normalized-3k}"
export DRM_WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-postw512c2full3r2lmroutenorm3k20260722}"

exec "$ROOT_DIR/scripts/run_local_pretrained_w512_c2_full3_r2lm_route_normalized12k.sh"
