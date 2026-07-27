#!/usr/bin/env bash
set -euo pipefail

# Durable continuation queued behind the reclaimed-host evaluation workflow
# and the separate width-2048 step-250k evaluation.  The prior width-1280
# run was paused after live step 208333; resume from its validated atomic
# step-200000 checkpoint and train through step 400000.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}"
RUN_ID="${DRM_RUN_ID:-${GROUP_ID}_halt_detached_replay75k}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$GROUP_ID/halt_detached_replay75k}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/halt_detached_replay75k}"
TRAIN_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_step200_lr_depthmatch}"
STEP250_SESSION="${DRM_STEP250_SESSION:-drm_w2048_step250_after_depth}"
START_STEP=200000
STOP_STEP=400000
LOG_FILE="$RUN_ROOT/resume_after_eval_queue.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}" WANDB_MODE=online
export WANDB_RUN_GROUP="$GROUP_ID"

wait_for_session_end() {
  local session="$1"
  while tmux has-session -t "$session" 2>/dev/null; do
    echo "[$(date -Is)] waiting for queue session=$session"
    sleep 60
  done
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the GH200 to become idle"
    sleep 30
  done
}

validate_checkpoint() {
  "$PYTHON_BIN" - "$CHECKPOINT_DIR/step_$START_STEP" <<'PY'
import sys
import torch
path = sys.argv[1]
payload = torch.load(path, map_location="cpu", weights_only=False)
actual = int(payload.get("step", -1))
if actual != 200000:
    raise SystemExit(f"{path}: expected step 200000, found {actual}")
print(f"validated resume checkpoint={path} step={actual}")
PY
}

echo "[$(date -Is)] queued width-1280 continuation after sessions=$PRIOR_SESSION,$STEP250_SESSION"
wait_for_session_end "$PRIOR_SESSION"
wait_for_session_end "$STEP250_SESSION"
wait_for_gpu
validate_checkpoint

DRM_CONFIG_NAME="$TRAIN_CONFIG_NAME" \
DRM_RUN_ID="$RUN_ID" \
DRM_RUN_ROOT="$RUN_ROOT" \
DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
DRM_GLOBAL_BATCH_SIZE=128 \
DRM_TOTAL_STEPS=1600000 \
DRM_START_STEP="$START_STEP" \
DRM_STOP_STEP="$STOP_STEP" \
DRM_LOAD_CHECKPOINT="$CHECKPOINT_DIR/step_$START_STEP" \
  bash scripts/run_long_pretrain_chunk.sh

touch "$RUN_ROOT/COMPLETE_400K"
echo "[$(date -Is)] width-1280 continuation complete checkpoint=$CHECKPOINT_DIR/step_$STOP_STEP"
