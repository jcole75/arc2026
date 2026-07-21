#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
QUEUE_STAMP="20260710_210021"
START_MODEL="/kaggle/input/codet5_small"
HOLD_FILE="${HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/codet5_diffmap_hard11.hold}"
HOLD_TOKEN="codet5_diffmap_hard11:${QUEUE_STAMP}:$$"
REPORT_PREFIX="codet5_hard11_diffmap_basecodet5_20000_10000_${QUEUE_STAMP}"
RELOAD_PATH="./model_fine_tuned_hard11_diffmap_basecodet5_${QUEUE_STAMP}"

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

require_file "$START_MODEL/pytorch_model.bin"
require_file "$START_MODEL/config.json"
require_file "data/arc-agi-1-5_eval_set_100_hard_challenges.json"
require_file "data/arc-agi-1-5_eval_set_100_hard_solutions.json"

mkdir -p "$(dirname "$HOLD_FILE")"
printf '%s\n' "$HOLD_TOKEN" > "$HOLD_FILE"
cleanup() {
  if [[ -f "$HOLD_FILE" ]] && grep -Fq "$HOLD_TOKEN" "$HOLD_FILE"; then
    rm -f "$HOLD_FILE"
    printf '[%s] Removed GPU hold file: %s\n' "$(date -Is)" "$HOLD_FILE"
  fi
}
trap cleanup EXIT

wait_for_gpu() {
  while true; do
    gpu_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d')"
    if [[ -z "$gpu_pids" ]]; then
      break
    fi
    printf '[%s] GPU busy with PIDs: %s\n' "$(date -Is)" "$(echo "$gpu_pids" | tr '\n' ' ')"
    ps -fp $gpu_pids || true
    sleep "$WAIT_INTERVAL"
  done
}

printf '[%s] Queued CodeT5-small hard11 difference-map TTT/AIRV experiment.\n' "$(date -Is)"
printf '[%s] Start model: %s\n' "$(date -Is)" "$START_MODEL"
printf '[%s] Report prefix: %s\n' "$(date -Is)" "$REPORT_PREFIX"

wait_for_gpu

env \
  PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  CUDA_VISIBLE_DEVICES=0 \
  MODEL_CONFIG_MODULES=codet5_small \
  DATA_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json \
  SOLUTIONS_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_solutions.json \
  TEST_MODE=1 \
  ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
  TEST_MODE_SAMPLE_SEED=42 \
  TEST_MODE_TASK_IDS=task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49 \
  TEST_MODE_NUM_TASKS=11 \
  TOTAL_TIME_MINUTES=720 \
  BUFFER_TIME_MINUTES=10 \
  SE=1 \
  GROUP_SIZE=11 \
  GLOBAL_TTT_ENABLED=true \
  TEST_MODE_TTT_ITEMS=20000 \
  TEST_MODE_INFERENCE_ITEMS=10000 \
  CODET5_SMALL_MODEL_PATH="$START_MODEL" \
  PRESERVE_FINETUNED_MODEL=true \
  RELOAD_PATH="$RELOAD_PATH" \
  CODET5_SELF_TTT_ENABLED=false \
  CODET5_EVAL_BATCH_SIZE=16 \
  CODET5_PREVIEW_INTERVAL_BATCHES=0 \
  CODET5_LBR_ENABLED=0 \
  CODET5_GENERATION_MODE=standard \
  CODET5_DIFFERENCE_MAP_ENABLED=true \
  CODET5_DIFFERENCE_MAP_LOSS_WEIGHT=0.2 \
  CODET5_DIFFERENCE_MAP_POSITIVE_WEIGHT=2.0 \
  CODET5_DIFFERENCE_MAP_HEAD_DIM=128 \
  CODET5_DIFFERENCE_MAP_DROPOUT=0.0 \
  .venv/bin/python -m src.main_implicit_grid_search --max-combinations 1 \
    --report-prefix "$REPORT_PREFIX" \
    --title "CodeT5 small hard11 difference-map auxiliary loss from base CodeT5-small 20k TTT 10k AIRV" \
    --run-title codet5_small_hard11_diffmap_basecodet5_20k_10k

printf '[%s] Hard11 difference-map experiment completed. Report prefix: %s\n' "$(date -Is)" "$REPORT_PREFIX"
