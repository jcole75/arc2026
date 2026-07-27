#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
TRAIN_SESSION="${DRM_TRAIN_SESSION:-drm_w1280_halt_detached_long_continue}"
QUEUE_SESSION="${DRM_QUEUE_SESSION:-drm_w1280_stop175_eval_pair}"

GROUP_1280="${DRM_GROUP_1280:-drm_w1280_c4_long_2week_20260721}"
GROUP_2048="${DRM_GROUP_2048:-drm_w2048_c4_long_20260722_lr3e5_h1600k}"
CHECKPOINT_1280="$REMOTE_BASE/checkpoints/$GROUP_1280/halt_detached_replay75k/step_175000"
CHECKPOINT_2048="$REMOTE_BASE/checkpoints/$GROUP_2048/halt_detached_after100k/step_125000"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
LOG_ROOT="$REMOTE_BASE/runs/drm_halt_detached_pair_eval_20260723"
LOG_FILE="$LOG_ROOT/orchestrator.log"

mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"

wait_for_file() {
  local path="$1" label="$2"
  until [[ -s "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 15
  done
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the GH200 to become idle"
    sleep 15
  done
}

validate_checkpoint() {
  local path="$1" expected_step="$2"
  "$PYTHON_BIN" - "$path" "$expected_step" <<'PY'
import sys
import torch

path, expected_step = sys.argv[1], int(sys.argv[2])
payload = torch.load(path, map_location="cpu", weights_only=False)
actual_step = int(payload.get("step", -1))
if actual_step != expected_step:
    raise SystemExit(f"{path}: expected step {expected_step}, found {actual_step}")
print(f"validated checkpoint={path} step={actual_step}")
PY
}

run_eval_1280() {
  DRM_LONG_GROUP_ID="$GROUP_1280" \
  DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE=160 \
  DRM_TTT_ADAPT_EPOCHS=100000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_EVAL_BATCH_SIZE=1024 \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG=w1280_c4_arc2_cosine_ttt \
    bash scripts/run_long_checkpoint_full_eval.sh \
      "$CHECKPOINT_1280" halt_detached_arc2_cosine5k_v2 175000
}

run_eval_2048() {
  local selection ttt_batch inference_batch
  selection="$REMOTE_BASE/runs/$GROUP_2048/halt_detached_after100k/batch_probes/eval/selected.json"
  ttt_batch=64
  inference_batch=512
  if [[ -s "$selection" ]]; then
    ttt_batch="$("$PYTHON_BIN" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["ttt_batch"])' \
      "$selection")"
    inference_batch="$("$PYTHON_BIN" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["inference_batch"])' \
      "$selection")"
  fi
  echo "[$(date -Is)] width-2048 eval batches: TTT=$ttt_batch inference=$inference_batch"
  DRM_LONG_GROUP_ID="$GROUP_2048" \
  DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE="$ttt_batch" \
  DRM_TTT_ADAPT_EPOCHS=100000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_EVAL_BATCH_SIZE="$inference_batch" \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG=w2048_c4_arc2_cosine_ttt \
    bash scripts/run_long_checkpoint_full_eval.sh \
      "$CHECKPOINT_2048" halt_detached_arc2_cosine5k 125000
}

echo "[$(date -Is)] queue session=$QUEUE_SESSION waiting for width-1280 step 175k"
wait_for_file "$CHECKPOINT_1280" "width-1280 halt-detached step-175k"
validate_checkpoint "$CHECKPOINT_1280" 175000
wait_for_file "$CHECKPOINT_2048" "width-2048 halt-detached step-125k"
validate_checkpoint "$CHECKPOINT_2048" 125000
wait_for_file "$EVAL_DATA/eval_suite_manifest.json" "ARC2-only AIRV-300 suite"

echo "[$(date -Is)] stopping width-1280 continuation after its atomic 175k checkpoint"
tmux kill-session -t "$TRAIN_SESSION" 2>/dev/null || true
wait_for_gpu

echo "[$(date -Is)] evaluating width-2048 step 125k"
run_eval_2048
wait_for_gpu

echo "[$(date -Is)] evaluating width-1280 step 175k"
run_eval_1280

touch "$LOG_ROOT/COMPLETE"
echo "[$(date -Is)] paired ARC2 milestone evaluations complete"
