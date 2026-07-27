#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_w2048_c4_long_lr3e5}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w2048_c4_long_20260722_lr3e5_h1600k}"
CONTROL_RUN_ID="${GROUP_ID}_control"
CONTROL_CHECKPOINT_DIR="$REMOTE_BASE/checkpoints/$GROUP_ID/control"
SOURCE_100K="$CONTROL_CHECKPOINT_DIR/step_100000"
RUN_ID="${DRM_RUN_ID:-${GROUP_ID}_halt_detached_after100k}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$GROUP_ID/halt_detached_after100k}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/halt_detached_after100k}"
TRAIN_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached}"
EVAL_CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc2_holdout30_aug300}"
POOL_MARKER="${DRM_POOL_MARKER:-$REMOTE_BASE/runs/drm_long_source_pool_build_20260721/COMPLETE}"
TOTAL_STEPS="${DRM_TOTAL_STEPS:-1600000}"
TRAIN_BATCH="${DRM_GLOBAL_BATCH_SIZE:-96}"
PROBE_ROOT="$RUN_ROOT/batch_probes/eval"
EVAL_SELECTION="$PROBE_ROOT/selected.json"
LOG_FILE="$RUN_ROOT/takeover_after_100k.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR" "$PROBE_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN DRM_LONG_GROUP_ID="$GROUP_ID"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}" WANDB_MODE=online
export WANDB_RUN_GROUP="$GROUP_ID"
export TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_drm_w2048_c4"

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for the second GH200 to become idle"
    sleep 15
  done
}

wait_for_file() {
  local path="$1" label="$2"
  until [[ -s "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 5
  done
}

wait_for_marker() {
  local path="$1" label="$2"
  until [[ -e "$path" ]]; do
    echo "[$(date -Is)] waiting for $label: $path"
    sleep 5
  done
}

stop_control_orchestrator() {
  echo "[$(date -Is)] step 100k is atomic; stopping old control orchestrator"
  tmux kill-session -t "$PRIOR_SESSION" 2>/dev/null || true
  pkill -TERM -f "$CONTROL_RUN_ID" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! pgrep -f "$CONTROL_RUN_ID" >/dev/null; then return; fi
    sleep 1
  done
  pkill -KILL -f "$CONTROL_RUN_ID" 2>/dev/null || true
}

select_eval_batches() {
  [[ -s "$EVAL_SELECTION" ]] && return
  wait_for_gpu
  SOURCE_CHECKPOINT="$SOURCE_100K" DATA_PATH="$EVAL_DATA" \
  PROBE_ROOT="$PROBE_ROOT" ROOT_DIR="$ROOT_DIR" PYTHON_BIN="$PYTHON_BIN" \
  DRM_EVAL_CONFIG_NAME="$EVAL_CONFIG_NAME" \
  TTT_BATCHES="32 48 64 80 96" TTT_PROBE_STEPS=20 TTT_COMPILE=1 \
  INFER_BATCHES="128 256 384 512 640" INFER_PROBE_BATCHES=8 \
  PROBE_TIMEOUT=1800 \
    bash scripts/probe_full_eval_batches.sh
  "$PYTHON_BIN" scripts/select_gh200_batch_probe.py \
    --mode eval --root "$PROBE_ROOT" --output "$EVAL_SELECTION"
}

run_eval() {
  local step="$1" checkpoint="$2" branch="$3"
  select_eval_batches
  local ttt_batch infer_batch
  ttt_batch="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["ttt_batch"])' "$EVAL_SELECTION")"
  infer_batch="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["inference_batch"])' "$EVAL_SELECTION")"
  wait_for_gpu
  DRM_EVAL_CONFIG_NAME="$EVAL_CONFIG_NAME" \
  DRM_EVAL_DATA_PATH="$EVAL_DATA" \
  DRM_TTT_BATCH_SIZE="$ttt_batch" \
  DRM_TTT_ADAPT_EPOCHS=5000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_EVAL_BATCH_SIZE="$infer_batch" \
  DRM_AIRV_VIEWS=300 \
  DRM_ARCH_CACHE_TAG=w2048_c4_arc2 \
    bash scripts/run_long_checkpoint_full_eval.sh \
      "$checkpoint" "$branch" "$step"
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
    load_override=()
    if (( current == 100000 )); then
      load_override=(DRM_LOAD_CHECKPOINT="$SOURCE_100K")
    fi
    if env "${load_override[@]}" \
      DRM_CONFIG_NAME="$TRAIN_CONFIG_NAME" \
      DRM_RUN_ID="$RUN_ID" DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
      DRM_GLOBAL_BATCH_SIZE="$TRAIN_BATCH" DRM_TOTAL_STEPS="$TOTAL_STEPS" \
      DRM_START_STEP="$current" DRM_STOP_STEP="$stop" \
      bash scripts/run_long_pretrain_chunk.sh; then
      return
    fi
    attempt=$((attempt + 1))
    sleep 300
  done
  return 1
}

echo "[$(date -Is)] takeover queued for control step 100k"
wait_for_file "$SOURCE_100K" "width-2048 control step-100k checkpoint"
stop_control_orchestrator
wait_for_file "$EVAL_DATA/eval_suite_manifest.json" "ARC2-only AIRV-300 dataset"
wait_for_marker "$POOL_MARKER" "expanded 80/15/5 source pools"
wait_for_gpu

run_eval 100000 "$SOURCE_100K" control_halt_detached_arc2

previous=100000
for milestone in 500000 1000000 1500000 1600000; do
  run_chunk "$previous" "$milestone"
  if (( milestone < 1600000 )); then
    run_eval "$milestone" "$CHECKPOINT_DIR/step_$milestone" halt_detached_arc2
  fi
  previous="$milestone"
done

touch "$RUN_ROOT/COMPLETE_1600K"
echo "[$(date -Is)] width-2048 halt-detached continuation complete"
