#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
TRAIN_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_pretrain_support_idfree_w1280_c4_long}"
TOTAL_STEPS="${DRM_TOTAL_STEPS:-1600000}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}"
RUN_ID="${DRM_RUN_ID:-${GROUP_ID}_control}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$GROUP_ID/control}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/control}"
POOL_MARKER="${DRM_POOL_MARKER:-$REMOTE_BASE/runs/drm_long_source_pool_build_20260721/COMPLETE}"
BOOTSTRAP_POOL="${DRM_BOOTSTRAP_POOL:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
TRUNK_MARKER="$REMOTE_BASE/runs/$GROUP_ID/TRUNK_100K_COMPLETE"
LOG_FILE="$RUN_ROOT/orchestrator.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR" "$(dirname "$TRUNK_MARKER")"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN
export DRM_LONG_GROUP_ID="$GROUP_ID" WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"
export WANDB_RUN_GROUP="$GROUP_ID" WANDB_MODE=online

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
    wait_for_gpu
    if DRM_CONFIG_NAME="$TRAIN_CONFIG_NAME" \
      DRM_RUN_ID="$RUN_ID" DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
      DRM_TOTAL_STEPS="$TOTAL_STEPS" \
      DRM_START_STEP="$current" DRM_STOP_STEP="$stop" \
      bash scripts/run_long_pretrain_chunk.sh; then
      return
    fi
    echo "[$(date -Is)] control chunk failed attempt=$attempt/$max_attempts; retrying from latest checkpoint"
    attempt=$((attempt + 1))
    sleep 300
  done
  echo "control chunk $start->$stop exhausted retries" >&2
  return 1
}

run_eval() {
  local step="$1"
  local attempt=1 max_attempts="${DRM_EVAL_MAX_ATTEMPTS:-3}"
  while (( attempt <= max_attempts )); do
    wait_for_gpu
    if bash scripts/run_long_checkpoint_full_eval.sh \
      "$CHECKPOINT_DIR/step_$step" control "$step"; then
      return
    fi
    echo "[$(date -Is)] control eval step=$step failed attempt=$attempt/$max_attempts"
    attempt=$((attempt + 1))
    sleep 300
  done
  return 1
}

echo "[$(date -Is)] control orchestrator started group=$GROUP_ID"
if [[ ! -s "$CHECKPOINT_DIR/step_100000" ]]; then
  if [[ ! -s "$BOOTSTRAP_POOL/mixture_manifest.json" ]]; then
    echo "missing validated 80/15/5 bootstrap corpus: $BOOTSTRAP_POOL" >&2
    exit 1
  fi
  echo "[$(date -Is)] starting shared trunk immediately on bootstrap 2.4M 80/15/5 corpus"
  export DRM_DATA_PATHS_OVERRIDE="[$BOOTSTRAP_POOL]"
  export DRM_DATA_SAMPLING_WEIGHTS_OVERRIDE=null
  export DRM_REQUIRED_DATA_PATH="$BOOTSTRAP_POOL"
  export DRM_EPOCHS_OVERRIDE=20
  export DRM_EVAL_INTERVAL_OVERRIDE=20
  run_chunk 0 100000
  unset DRM_DATA_PATHS_OVERRIDE DRM_DATA_SAMPLING_WEIGHTS_OVERRIDE
  unset DRM_REQUIRED_DATA_PATH DRM_EPOCHS_OVERRIDE DRM_EVAL_INTERVAL_OVERRIDE
fi
touch "$TRUNK_MARKER"
echo "[$(date -Is)] shared 100k reconstruction trunk is available"
wait_for_marker "$POOL_MARKER" "validated expanded source pools"

previous=100000
for milestone in 400000 800000 1200000 1600000; do
  run_chunk "$previous" "$milestone"
  run_eval "$milestone"
  previous="$milestone"
done
touch "$RUN_ROOT/COMPLETE_1600K"
echo "[$(date -Is)] control branch and sparse milestone evaluations complete"
