#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
cd "$ROOT_DIR"

QUEUE_STAMP="${QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
START_MODEL="${CODET5_SMALL_MODEL_PATH:-/kaggle/input/codet5_small}"
GLOBAL_HOLD_FILE="${GLOBAL_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="codet5_hard11_gridfeatures_fixed_50k_5k:${QUEUE_STAMP}:$$"
RUN_LOG="${RUN_LOG:-run_logs/codet5_hard11_gridfeatures_fixed_50000_5000_${QUEUE_STAMP}.log}"
REPORT_PREFIX="codet5_hard11_gridfeatures_fixed_50000_5000_${QUEUE_STAMP}"
FALLBACK_CHECKPOINT="./model_fine_tuned_hard11_gridfeatures_diffmap_${QUEUE_STAMP}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
HOLD_ACQUIRED=false

mkdir -p "$(dirname "$RUN_LOG")"
exec > >(tee -a "$RUN_LOG") 2>&1

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

checkpoint_complete() {
  local path="$1"
  [[ -s "$path/config.json" ]] \
    && [[ -s "$path/model.safetensors" ]] \
    && [[ -s "$path/tokenizer.json" ]] \
    && [[ -s "$path/grid_feature_head.pt" ]] \
    && [[ -s "$path/grid_feature_head_config.json" ]]
}

resolve_checkpoint() {
  if [[ -n "$CHECKPOINT_PATH" ]] && checkpoint_complete "$CHECKPOINT_PATH"; then
    printf '%s\n' "$CHECKPOINT_PATH"
    return 0
  fi

  local path
  while IFS= read -r path; do
    if checkpoint_complete "$path"; then
      printf '%s\n' "$path"
      return 0
    fi
  done < <(find "$ROOT_DIR" -maxdepth 1 -type d -name 'model_fine_tuned_hard11_gridfeatures_diffmap_*' -print | sort -r)
  return 1
}

cleanup() {
  if [[ "$HOLD_ACQUIRED" == true ]] && [[ -f "$GLOBAL_HOLD_FILE" ]] && grep -Fq "$HOLD_TOKEN" "$GLOBAL_HOLD_FILE"; then
    rm -f "$GLOBAL_HOLD_FILE"
    printf '[%s] Removed GPU hold file: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
  fi
}
trap cleanup EXIT

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

acquire_gpu_hold() {
  mkdir -p "$(dirname "$GLOBAL_HOLD_FILE")"
  while true; do
    local pids
    pids="$(gpu_pids)"
    if [[ -n "$pids" ]]; then
      printf '[%s] GPU busy with PIDs: %s\n' "$(date -Is)" "$(echo "$pids" | tr '\n' ' ')"
      ps -fp $pids || true
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if [[ -e "$GLOBAL_HOLD_FILE" ]]; then
      printf '[%s] GPU is free but hold exists; waiting: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if (set -o noclobber; printf '%s\n' "$HOLD_TOKEN" > "$GLOBAL_HOLD_FILE") 2>/dev/null; then
      HOLD_ACQUIRED=true
      pids="$(gpu_pids)"
      if [[ -z "$pids" ]]; then
        printf '[%s] Acquired GPU hold: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
        return
      fi
      cleanup
      HOLD_ACQUIRED=false
    fi
    sleep "$WAIT_INTERVAL"
  done
}

require_file "$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
require_file "$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json"

MODE="full_ttt"
if resolved_checkpoint="$(resolve_checkpoint)"; then
  MODE="checkpoint_airv"
  CHECKPOINT_PATH="$resolved_checkpoint"
else
  CHECKPOINT_PATH="${CHECKPOINT_PATH:-$FALLBACK_CHECKPOINT}"
  require_file "$START_MODEL/pytorch_model.bin"
  require_file "$START_MODEL/config.json"
fi

printf '[%s] Queued fixed CodeT5-small ARC 1.5 hard11 grid-feature evaluation.\n' "$(date -Is)"
printf '[%s] Mode: %s\n' "$(date -Is)" "$MODE"
printf '[%s] Settings: TTT=50000 AIRV=5000; grid features=enabled; rerank=enabled; dimensions=99.5%% support.\n' "$(date -Is)"
printf '[%s] Checkpoint/output path: %s\n' "$(date -Is)" "$CHECKPOINT_PATH"

acquire_gpu_hold

if [[ "$MODE" == "checkpoint_airv" ]]; then
  MODEL_CONFIG_MODULES="src.modules.config.model_configs.codet5_small_airv_decode_only"
  MODEL_PATH="$CHECKPOINT_PATH"
  GLOBAL_TTT_ENABLED=false
  TTT_ITEMS=0
else
  MODEL_CONFIG_MODULES="codet5_small"
  MODEL_PATH="$START_MODEL"
  GLOBAL_TTT_ENABLED=true
  TTT_ITEMS=50000
fi

env \
  PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH="$ROOT_DIR" \
  MODEL_CONFIG_MODULES="$MODEL_CONFIG_MODULES" \
  DATA_PATH="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json" \
  SOLUTIONS_PATH="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json" \
  TEST_MODE=1 \
  ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
  TEST_MODE_SAMPLE_SEED=42 \
  TEST_MODE_TASK_IDS=task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49 \
  TEST_MODE_NUM_TASKS=11 \
  TOTAL_TIME_MINUTES=720 \
  BUFFER_TIME_MINUTES=10 \
  SE=1 \
  GROUP_SIZE=11 \
  GLOBAL_TTT_ENABLED="$GLOBAL_TTT_ENABLED" \
  TEST_MODE_TTT_ITEMS="$TTT_ITEMS" \
  TEST_MODE_INFERENCE_ITEMS=5000 \
  CODET5_AIRV_DECODE_INFERENCE_ITEMS=5000 \
  CODET5_SMALL_MODEL_PATH="$MODEL_PATH" \
  CODET5_TRAINING_SEED=42 \
  PRESERVE_FINETUNED_MODEL=true \
  RELOAD_PATH="$CHECKPOINT_PATH" \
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
  CODET5_GRID_FEATURES_ENABLED=true \
  CODET5_GRID_FEATURES_LOSS_WEIGHT=0.2 \
  CODET5_GRID_FEATURES_HEAD_DIM=256 \
  CODET5_GRID_FEATURES_DROPOUT=0.0 \
  CODET5_GRID_FEATURE_RERANK_ENABLED=true \
  CODET5_GRID_FEATURE_DIMENSION_MASS=0.995 \
  CODET5_GRID_FEATURE_HARD_DIMENSIONS=true \
  .venv/bin/python -m src.main_implicit_grid_search --max-combinations 1 \
    --report-prefix "$REPORT_PREFIX" \
    --title "CodeT5 small ARC 1.5 hard11 fixed grid-feature AIRV evaluation" \
    --run-title codet5_small_hard11_gridfeatures_fixed_50k_5k

printf '[%s] Fixed CodeT5-small hard11 evaluation completed. Report prefix: %s\n' "$(date -Is)" "$REPORT_PREFIX"
