#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_halt_detach_100k}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}"
RUN_ID="${DRM_RUN_ID:-${GROUP_ID}_halt_detached_replay75k}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$GROUP_ID/halt_detached_replay75k}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/halt_detached_replay75k}"
TRAIN_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached}"
EVAL_CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
POOL_MARKER="${DRM_POOL_MARKER:-$REMOTE_BASE/runs/drm_long_source_pool_build_20260721/COMPLETE}"
TOTAL_STEPS="${DRM_TOTAL_STEPS:-1600000}"
LOG_FILE="$RUN_ROOT/continuation_after_100k.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN DRM_LONG_GROUP_ID="$GROUP_ID"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}" WANDB_MODE=online
export WANDB_RUN_GROUP="$GROUP_ID"

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the GH200 to become idle"
    sleep 30
  done
}

wait_for_file() {
  local path="$1" label="$2"
  until [[ -s "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 30
  done
}

wait_for_marker() {
  local path="$1" label="$2"
  until [[ -e "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 30
  done
}

run_chunk() {
  local start="$1" stop="$2" current="$1" attempt=1
  [[ -s "$CHECKPOINT_DIR/step_$stop" ]] && return
  while (( attempt <= 5 )); do
    for checkpoint in "$CHECKPOINT_DIR"/step_*; do
      [[ -s "$checkpoint" ]] || continue
      candidate="${checkpoint##*_}"
      if (( candidate >= start && candidate < stop && candidate > current )); then
        current="$candidate"
      fi
    done
    wait_for_gpu
    if DRM_CONFIG_NAME="$TRAIN_CONFIG_NAME" \
      DRM_RUN_ID="$RUN_ID" DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" DRM_GLOBAL_BATCH_SIZE=128 \
      DRM_TOTAL_STEPS="$TOTAL_STEPS" \
      DRM_START_STEP="$current" DRM_STOP_STEP="$stop" \
      bash scripts/run_long_pretrain_chunk.sh; then
      return
    fi
    attempt=$((attempt + 1))
    sleep 300
  done
  return 1
}

run_eval() {
  local step="$1"
  wait_for_gpu
  DRM_EVAL_CONFIG_NAME="$EVAL_CONFIG_NAME" \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE=160 \
  DRM_TTT_ADAPT_EPOCHS=5000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_EVAL_BATCH_SIZE=1024 \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG=w1280_c4_arc2 \
    bash scripts/run_long_checkpoint_full_eval.sh \
      "$CHECKPOINT_DIR/step_$step" halt_detached_arc2 "$step"
}

echo "[$(date -Is)] queued behind session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do sleep 30; done
wait_for_file "$CHECKPOINT_DIR/step_100000" "halt-detached step-100k checkpoint"
wait_for_file "$EVAL_DATA/eval_suite_manifest.json" "ARC2-only AIRV-300 dataset"
wait_for_marker "$POOL_MARKER" "expanded 80/15/5 source pools"
wait_for_gpu

previous=100000
for milestone in 400000 800000 1200000 1600000; do
  run_chunk "$previous" "$milestone"
  run_eval "$milestone"
  previous="$milestone"
done

touch "$RUN_ROOT/COMPLETE_1600K"
echo "[$(date -Is)] width-1280 halt-detached continuation complete"
