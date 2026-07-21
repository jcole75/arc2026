#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export ROOT_DIR
export DRM_SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_support_variants/sources_seed42/control_recurrent_conditioning/step_0}"
export DRM_GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_recurrent_conditioning_ttt4k_airv32_seed42}"
export DRM_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_eval_recurrent_conditioning}"
export DRM_EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
export DRM_VARIANT_NAME="${DRM_VARIANT_NAME:-control_recurrent_conditioning}"
export DRM_VARIANT_MODE="${DRM_VARIANT_MODE:-recurrent_conditioning}"
export DRM_EXPERIMENT_NAME="${DRM_EXPERIMENT_NAME:-recurrent_mode_step_conditioning_vs_completed_control}"
export DRM_LOG_PREFIX="${DRM_LOG_PREFIX:-local-recurrent-conditioning}"

exec "$ROOT_DIR/scripts/run_local_arc1_spatial.sh"
