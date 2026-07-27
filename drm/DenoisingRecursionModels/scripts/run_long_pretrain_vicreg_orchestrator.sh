#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}"
RUN_ID="${DRM_RUN_ID:-${GROUP_ID}_vicreg}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$GROUP_ID/vicreg}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/vicreg}"
CONTROL_CHECKPOINT_DIR="${DRM_CONTROL_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/control}"
POOL_MARKER="${DRM_POOL_MARKER:-$REMOTE_BASE/runs/drm_long_source_pool_build_20260721/COMPLETE}"
TRUNK_MARKER="$REMOTE_BASE/runs/$GROUP_ID/TRUNK_100K_COMPLETE"
LOG_FILE="$RUN_ROOT/orchestrator.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN
export DRM_LONG_GROUP_ID="$GROUP_ID" WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"
export WANDB_RUN_GROUP="$GROUP_ID" WANDB_MODE=online

wait_for_file() {
  local path="$1" label="$2"
  until [[ -s "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 60
  done
}

wait_for_marker() {
  local path="$1" label="$2"
  until [[ -e "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 60
  done
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for this GH200 to become idle"
    sleep 60
  done
}

run_chunk() {
  local start="$1" stop="$2"
  if [[ -s "$CHECKPOINT_DIR/step_$stop" ]]; then
    echo "[$(date -Is)] checkpoint step_$stop already exists; skipping chunk"
    return
  fi
  local attempt=1 current="$start" max_attempts="${DRM_CHUNK_MAX_ATTEMPTS:-5}"
  while (( attempt <= max_attempts )); do
    for checkpoint in "$CHECKPOINT_DIR"/step_*; do
      [[ -s "$checkpoint" ]] || continue
      candidate="${checkpoint##*_}"
      if (( candidate >= start && candidate < stop && candidate > current )); then
        current="$candidate"
      fi
    done
    local load_checkpoint="$CHECKPOINT_DIR/step_$current"
    if (( current == 100000 )); then
      load_checkpoint="$CONTROL_CHECKPOINT_DIR/step_100000"
    fi
    wait_for_gpu
    if DRM_CONFIG_NAME=cfg_pretrain_support_idfree_w1280_c4_long_vicreg \
      DRM_RUN_ID="$RUN_ID" DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
      DRM_LOAD_CHECKPOINT="$load_checkpoint" \
      DRM_START_STEP="$current" DRM_STOP_STEP="$stop" \
      bash scripts/run_long_pretrain_chunk.sh; then
      return
    fi
    echo "[$(date -Is)] VICReg chunk failed attempt=$attempt/$max_attempts; retrying from latest checkpoint"
    attempt=$((attempt + 1))
    sleep 300
  done
  echo "VICReg chunk $start->$stop exhausted retries" >&2
  return 1
}

run_eval() {
  local step="$1"
  local attempt=1 max_attempts="${DRM_EVAL_MAX_ATTEMPTS:-3}"
  while (( attempt <= max_attempts )); do
    wait_for_gpu
    if bash scripts/run_long_checkpoint_full_eval.sh \
      "$CHECKPOINT_DIR/step_$step" vicreg "$step"; then
      return
    fi
    echo "[$(date -Is)] VICReg eval step=$step failed attempt=$attempt/$max_attempts"
    attempt=$((attempt + 1))
    sleep 300
  done
  return 1
}

echo "[$(date -Is)] VICReg orchestrator started group=$GROUP_ID"
wait_for_marker "$TRUNK_MARKER" "shared 100k reconstruction trunk"
wait_for_file "$CONTROL_CHECKPOINT_DIR/step_100000" "shared trunk checkpoint"
wait_for_marker "$POOL_MARKER" "validated expanded source pools"

previous=100000
for milestone in 400000 800000 1200000 1600000; do
  run_chunk "$previous" "$milestone"
  run_eval "$milestone"
  previous="$milestone"
done
touch "$RUN_ROOT/COMPLETE_1600K"
echo "[$(date -Is)] VICReg branch and sparse milestone evaluations complete"
