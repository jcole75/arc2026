#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
TRAIN_CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_pretrain_support_idfree_w2048_c4_long}"
TOTAL_STEPS="${DRM_TOTAL_STEPS:-1600000}"
PRIOR_SESSION="${DRM_PRIOR_SESSION:-drm_c4_width_ceiling_queue}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w2048_c4_long_20260722}"
RUN_ID="${DRM_RUN_ID:-${GROUP_ID}_control}"
RUN_ROOT="${DRM_RUN_ROOT:-$REMOTE_BASE/runs/$GROUP_ID/control}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$GROUP_ID/control}"
POOL_MARKER="${DRM_POOL_MARKER:-$REMOTE_BASE/runs/drm_long_source_pool_build_20260721/COMPLETE}"
BENCHMARK_DATA="${DRM_BENCHMARK_DATA:-$REMOTE_BASE/data/drm_hf_80_15_5_diverse2p4m_seed42}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
TRAIN_PROBE_ROOT="$RUN_ROOT/batch_probes/pretrain"
EVAL_PROBE_ROOT="$RUN_ROOT/batch_probes/eval"
TRAIN_SELECTION="$TRAIN_PROBE_ROOT/selected.json"
EVAL_SELECTION="$EVAL_PROBE_ROOT/selected.json"
LOG_FILE="$RUN_ROOT/orchestrator.log"

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR" "$TRAIN_PROBE_ROOT" "$EVAL_PROBE_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export DRM_REMOTE_BASE="$REMOTE_BASE" PYTHON_BIN DRM_LONG_GROUP_ID="$GROUP_ID"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}" WANDB_MODE=online
export WANDB_RUN_GROUP="$GROUP_ID"
export TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_drm_w2048_c4"

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for second GH200 to become idle"
    sleep 60
  done
}

echo "[$(date -Is)] queued 2048x4 run behind tmux session=$PRIOR_SESSION"
while tmux has-session -t "$PRIOR_SESSION" 2>/dev/null; do sleep 60; done
while [[ ! -e "$POOL_MARKER" ]]; do
  echo "[$(date -Is)] waiting for validated expanded 80/15/5 pools"
  sleep 60
done
wait_for_gpu

if [[ ! -s "$TRAIN_SELECTION" ]]; then
  echo "[$(date -Is)] probing 2048x4 pretraining batch sizes"
  for batch in 64 80 96 112 128; do
    output="$TRAIN_PROBE_ROOT/batch_$batch.json"
    [[ -s "$output" ]] && continue
    set +e
    timeout --signal=TERM --kill-after=30 1200 \
      "$PYTHON_BIN" benchmark_vicreg_training.py \
        --data-path "$BENCHMARK_DATA" \
        --config-name "$TRAIN_CONFIG_NAME" \
        --batch-size "$batch" --warmup-steps 2 --measure-steps 5 --compile \
        --override data_sampling_weights=null \
        --override support_aux_loss=none \
        --output "$output" \
        > "$TRAIN_PROBE_ROOT/batch_$batch.log" 2>&1
    status=$?
    set -e
    echo "[batch-probe] pretrain batch=$batch status=$status"
  done
  "$PYTHON_BIN" scripts/select_gh200_batch_probe.py \
    --mode pretrain --root "$TRAIN_PROBE_ROOT" --output "$TRAIN_SELECTION"
fi
TRAIN_BATCH="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["training_batch"])' "$TRAIN_SELECTION")"
echo "[$(date -Is)] selected 2048x4 pretraining batch=$TRAIN_BATCH"

run_chunk() {
  local start="$1" stop="$2" current="$1" attempt=1
  [[ -s "$CHECKPOINT_DIR/step_$stop" ]] && return
  while (( attempt <= 5 )); do
    for checkpoint in "$CHECKPOINT_DIR"/step_*; do
      [[ -s "$checkpoint" ]] || continue
      candidate="${checkpoint##*_}"
      if (( candidate >= start && candidate < stop && candidate > current )); then current="$candidate"; fi
    done
    wait_for_gpu
    if DRM_CONFIG_NAME="$TRAIN_CONFIG_NAME" \
      DRM_RUN_ID="$RUN_ID" DRM_RUN_ROOT="$RUN_ROOT" \
      DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" DRM_GLOBAL_BATCH_SIZE="$TRAIN_BATCH" \
      DRM_TOTAL_STEPS="$TOTAL_STEPS" \
      DRM_START_STEP="$current" DRM_STOP_STEP="$stop" \
      bash scripts/run_long_pretrain_chunk.sh; then return; fi
    attempt=$((attempt + 1)); sleep 300
  done
  return 1
}

select_eval_batches() {
  local checkpoint="$1"
  [[ -s "$EVAL_SELECTION" ]] && return
  wait_for_gpu
  echo "[$(date -Is)] probing independent 2048x4 TTT and inference batches"
  SOURCE_CHECKPOINT="$checkpoint" DATA_PATH="$EVAL_DATA" \
  PROBE_ROOT="$EVAL_PROBE_ROOT" ROOT_DIR="$ROOT_DIR" PYTHON_BIN="$PYTHON_BIN" \
  DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_eval \
  TTT_BATCHES="64 80 96 112 128" TTT_PROBE_STEPS=20 TTT_COMPILE=1 \
  INFER_BATCHES="256 384 512 640 768" INFER_PROBE_BATCHES=8 \
  PROBE_TIMEOUT=1800 \
  bash scripts/probe_full_eval_batches.sh
  "$PYTHON_BIN" scripts/select_gh200_batch_probe.py \
    --mode eval --root "$EVAL_PROBE_ROOT" --output "$EVAL_SELECTION"
}

run_eval() {
  local step="$1" checkpoint="$CHECKPOINT_DIR/step_$1"
  local attempt=1 max_attempts="${DRM_EVAL_MAX_ATTEMPTS:-3}"
  while (( attempt <= max_attempts )); do
    if select_eval_batches "$checkpoint"; then
      local ttt_batch infer_batch
      ttt_batch="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["ttt_batch"])' "$EVAL_SELECTION")"
      infer_batch="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["inference_batch"])' "$EVAL_SELECTION")"
      wait_for_gpu
      if DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w2048_c4_eval \
        DRM_TTT_BATCH_SIZE="$ttt_batch" DRM_EVAL_BATCH_SIZE="$infer_batch" \
        DRM_ARCH_CACHE_TAG=w2048_c4 \
        bash scripts/run_long_checkpoint_full_eval.sh "$checkpoint" control "$step"; then
        return
      fi
    fi
    echo "[$(date -Is)] 2048x4 eval step=$step failed attempt=$attempt/$max_attempts"
    attempt=$((attempt + 1))
    sleep 300
  done
  return 1
}

previous=0
for milestone in 100000 500000 1000000 1500000 1600000; do
  run_chunk "$previous" "$milestone"
  # Keep the final 100k training tail, but do not spend another full TTT/AIRV
  # eval only 100k after the deliberately sparse 1.5M milestone.
  if (( milestone < 1600000 )); then
    run_eval "$milestone"
  fi
  previous="$milestone"
done
touch "$RUN_ROOT/COMPLETE_1600K"
echo "[$(date -Is)] 2048x4 pretraining and sparse full evaluations complete"
