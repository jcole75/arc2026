#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}"
CONTROL_RUN_ID="${GROUP_ID}_control"
CONTROL_CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/control"
SOURCE_75K="$CONTROL_CHECKPOINT_DIR/step_75000"
SOURCE_100K="$CONTROL_CHECKPOINT_DIR/step_100000"
BOOTSTRAP_POOL="${DRM_BOOTSTRAP_POOL:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
POOL_MARKER="$REMOTE_BASE/runs/drm_long_source_pool_build_20260721/COMPLETE"
POOL_MARKER_HOLD="${POOL_MARKER}.halt_ablation_hold"

ABLATION_RUN_ID="${GROUP_ID}_halt_detached_replay75k"
ABLATION_RUN_ROOT="$REMOTE_BASE/runs/$GROUP_ID/halt_detached_replay75k"
ABLATION_CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/halt_detached_replay75k"
LOG_FILE="$ABLATION_RUN_ROOT/orchestrator.log"

mkdir -p "$ABLATION_RUN_ROOT" "$ABLATION_CHECKPOINT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"
export WANDB_RUN_GROUP="${GROUP_ID}_halt_loss_ablation"

wait_for_file() {
  local path="$1" label="$2"
  until [[ -s "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 30
  done
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the GH200 to become idle"
    sleep 30
  done
}

wait_for_file "$SOURCE_75K" "control step-75k checkpoint"
wait_for_file "$SOURCE_100K" "control step-100k checkpoint"
wait_for_gpu

# The expanded-pool completion marker is temporarily held aside, so the
# original orchestrator waits after its 75k->100k child finishes. Once the GPU
# is idle it is safe to remove that session and restore the truthful marker.
tmux kill-session -t drm_long_control 2>/dev/null || true
if [[ -e "$POOL_MARKER_HOLD" && ! -e "$POOL_MARKER" ]]; then
  mv "$POOL_MARKER_HOLD" "$POOL_MARKER"
fi

echo "[$(date -Is)] evaluating the matched control at step 100k"
DRM_LONG_GROUP_ID="$GROUP_ID" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_lr6e5_eval \
  bash scripts/run_long_checkpoint_full_eval.sh \
    "$SOURCE_100K" control_lr6e5 100000

echo "[$(date -Is)] replaying steps 75k->100k with halt features detached"
DRM_CONFIG_NAME=cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached \
DRM_RUN_ID="$ABLATION_RUN_ID" \
DRM_RUN_ROOT="$ABLATION_RUN_ROOT" \
DRM_CHECKPOINT_DIR="$ABLATION_CHECKPOINT_DIR" \
DRM_TOTAL_STEPS=1600000 \
DRM_START_STEP=75000 \
DRM_STOP_STEP=100000 \
DRM_LOAD_CHECKPOINT="$SOURCE_75K" \
DRM_DATA_PATHS_OVERRIDE="[$BOOTSTRAP_POOL]" \
DRM_DATA_SAMPLING_WEIGHTS_OVERRIDE=null \
DRM_REQUIRED_DATA_PATH="$BOOTSTRAP_POOL" \
DRM_EPOCHS_OVERRIDE=20 \
DRM_EVAL_INTERVAL_OVERRIDE=20 \
DRM_GLOBAL_BATCH_SIZE=128 \
  bash scripts/run_long_pretrain_chunk.sh

echo "[$(date -Is)] evaluating halt-detached step 100k"
DRM_LONG_GROUP_ID="$GROUP_ID" \
DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_halt_detached_eval \
  bash scripts/run_long_checkpoint_full_eval.sh \
    "$ABLATION_CHECKPOINT_DIR/step_100000" halt_detached_lr6e5 100000

touch "$ABLATION_RUN_ROOT/COMPLETE"
echo "[$(date -Is)] matched halt-loss ablation complete"
