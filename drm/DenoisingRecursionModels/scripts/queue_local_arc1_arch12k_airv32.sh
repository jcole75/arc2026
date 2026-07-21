#!/usr/bin/env bash
set -euo pipefail

# Eight-hour RTX 3090 architecture queue. Every arm starts from its validated
# untrained step-zero checkpoint, receives matched full-weight TTT, and is
# evaluated with the same 32-view ARC-AGI-1 easy suite.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
QUEUE_ID="${DRM_QUEUE_ID:-local_arc1_easy_arch_ttt12k_airv32_seed42_20260719}"
RUN_ROOT="${DRM_RUN_ROOT:-$ROOT_DIR/results/$QUEUE_ID}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$ROOT_DIR/checkpoints/$QUEUE_ID}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-12000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-12600}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"

mkdir -p "$RUN_ROOT" "$ADAPT_ROOT"

run_stage() {
  local name="$1"
  shift
  echo "[arch12k-queue] $(date -Is) starting $name"
  "$@"
  echo "[arch12k-queue] $(date -Is) completed $name"
}

common_env=(
  ROOT_DIR="$ROOT_DIR"
  DRM_TTT_MAX_STEPS="$TTT_STEPS"
  DRM_TTT_ADAPT_EPOCHS="$TTT_EPOCHS"
  DRM_TTT_BATCH_SIZE="$TTT_BATCH_SIZE"
  DRM_EVAL_DATA_PATH="$DATA_PATH"
  DRM_LOG_EVERY=100
)

CONTROL_ROOT="$RUN_ROOT/control"
CONTROL_SUMMARY="$CONTROL_ROOT/summary.json"

echo "[arch12k-queue] queue=$QUEUE_ID"
echo "[arch12k-queue] order=control,spatial_convswiglu,prefix_memory,recurrent_conditioning"
echo "[arch12k-queue] TTT_steps=$TTT_STEPS TTT_batch=$TTT_BATCH_SIZE AIRV_views=32"

run_stage control \
  env "${common_env[@]}" \
    DRM_BRANCHES=control \
    DRM_GROUP_ROOT="$CONTROL_ROOT" \
    DRM_ADAPT_ROOT="$ADAPT_ROOT/control" \
    DRM_EVAL_BATCH_SIZE=1024 \
    "$ROOT_DIR/scripts/run_local_arc1_changemap_long_ttt.sh"

run_stage spatial_convswiglu \
  env "${common_env[@]}" \
    DRM_CONTROL_SUMMARY="$CONTROL_SUMMARY" \
    DRM_GROUP_ROOT="$RUN_ROOT/spatial_convswiglu" \
    DRM_ADAPT_ROOT="$ADAPT_ROOT/spatial_convswiglu" \
    "$ROOT_DIR/scripts/run_local_arc1_spatial.sh"

run_stage prefix_memory \
  env "${common_env[@]}" \
    DRM_CONTROL_SUMMARY="$CONTROL_SUMMARY" \
    DRM_GROUP_ROOT="$RUN_ROOT/prefix_memory" \
    DRM_ADAPT_ROOT="$ADAPT_ROOT/prefix_memory" \
    "$ROOT_DIR/scripts/run_local_arc1_prefixmemory.sh"

run_stage recurrent_conditioning \
  env "${common_env[@]}" \
    DRM_CONTROL_SUMMARY="$CONTROL_SUMMARY" \
    DRM_GROUP_ROOT="$RUN_ROOT/recurrent_conditioning" \
    DRM_ADAPT_ROOT="$ADAPT_ROOT/recurrent_conditioning" \
    "$ROOT_DIR/scripts/run_local_arc1_recurrent_conditioning.sh"

touch "$RUN_ROOT/done"
echo "[arch12k-queue] $(date -Is) complete run_root=$RUN_ROOT"
