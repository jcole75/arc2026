#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
cd "$ROOT_DIR"

QUEUE_STAMP="${QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$ROOT_DIR/model_fine_tuned_hard11_gridfeatures_diffmap_20260712_054827}"
DATASET_PATH="$ROOT_DIR/data/arc-agi-2_evaluation_challenges.json"
SOLUTIONS_PATH="$ROOT_DIR/data/arc-agi-2_evaluation_solutions.json"
GLOBAL_HOLD_FILE="${GLOBAL_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="codet5_arc2_30_legacy_metadata_confidence_5k:${QUEUE_STAMP}:$$"
RUN_LOG="${RUN_LOG:-run_logs/codet5_arc2_30_legacy_metadata_confidence_5000_${QUEUE_STAMP}.log}"
REPORT_PREFIX="codet5_arc2_30_legacy_metadata_confidence_5000_${QUEUE_STAMP}"
SWEEP_OUTPUT="test_reports/${REPORT_PREFIX}_sweep.json"
HOLD_ACQUIRED=false

mkdir -p "$(dirname "$RUN_LOG")"
exec > >(tee -a "$RUN_LOG") 2>&1

require_file() {
  if [[ ! -s "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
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
      if [[ -z "$(gpu_pids)" ]]; then
        printf '[%s] Acquired GPU hold: %s\n' "$(date -Is)" "$GLOBAL_HOLD_FILE"
        return
      fi
      cleanup
      HOLD_ACQUIRED=false
    fi
    sleep "$WAIT_INTERVAL"
  done
}

require_file "$CHECKPOINT_PATH/config.json"
require_file "$CHECKPOINT_PATH/model.safetensors"
require_file "$CHECKPOINT_PATH/tokenizer.json"
require_file "$DATASET_PATH"
require_file "$SOLUTIONS_PATH"

RESOLVED_DATASET="$(env ARC_DATA_PATH="$DATASET_PATH" DATA_PATH="$DATASET_PATH" .venv/bin/python -c 'from src.modules.config.paths import get_data_path; print(get_data_path())')"
if [[ "$(realpath "$RESOLVED_DATASET")" != "$(realpath "$DATASET_PATH")" ]]; then
  echo "Dataset resolution mismatch: requested=$DATASET_PATH resolved=$RESOLVED_DATASET" >&2
  exit 1
fi

printf '[%s] Queued CodeT5-small confidence capture on a seeded ARC-2 evaluation 30-task slice.\n' "$(date -Is)"
printf '[%s] Dataset=%s Solutions=%s Checkpoint=%s AIRV=5000 batch=4.\n' \
  "$(date -Is)" "$DATASET_PATH" "$SOLUTIONS_PATH" "$CHECKPOINT_PATH"

RUN_STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
acquire_gpu_hold

env \
  PYTHONUNBUFFERED=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH="$ROOT_DIR" \
  MODEL_CONFIG_MODULES=src.modules.config.model_configs.codet5_small_airv_decode_only \
  ARC_DATA_PATH="$DATASET_PATH" \
  DATA_PATH="$DATASET_PATH" \
  SOLUTIONS_PATH="$SOLUTIONS_PATH" \
  TEST_MODE=1 \
  ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
  TEST_MODE_SAMPLE_SEED=42 \
  TEST_MODE_TASK_IDS= \
  TEST_MODE_NUM_TASKS=30 \
  TOTAL_TIME_MINUTES=720 \
  BUFFER_TIME_MINUTES=10 \
  SE=1 \
  GROUP_SIZE=30 \
  GLOBAL_TTT_ENABLED=false \
  TEST_MODE_TTT_ITEMS=0 \
  TEST_MODE_INFERENCE_ITEMS=5000 \
  CODET5_AIRV_DECODE_INFERENCE_ITEMS=5000 \
  CODET5_SMALL_MODEL_PATH="$CHECKPOINT_PATH" \
  PRESERVE_FINETUNED_MODEL=true \
  CODET5_EVAL_BATCH_SIZE=4 \
  CODET5_PREVIEW_INTERVAL_BATCHES=0 \
  CODET5_LBR_ENABLED=0 \
  CODET5_GENERATION_MODE=standard \
  CODET5_LEGACY_METADATA_ENABLED=true \
  CODET5_LEGACY_METADATA_CAPTURE_TOKEN_CONFIDENCE=true \
  CODET5_LEGACY_METADATA_RERANK_ENABLED=false \
  CODET5_LEGACY_METADATA_HARD_FILTER=false \
  CODET5_GRID_FEATURES_ENABLED=false \
  CODET5_GRID_FEATURE_RERANK_ENABLED=false \
  CODET5_DIFFERENCE_MAP_ENABLED=false \
  CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false \
  CODET5_SYMBOLIC_FILTERS_ENABLED=false \
  SIDECARRANK_AIRV_ENABLED=false \
  .venv/bin/python -m src.main_implicit_grid_search --max-combinations 1 \
    --report-prefix "$REPORT_PREFIX" \
    --title "CodeT5 small ARC-2 30 legacy metadata token-confidence capture" \
    --run-title codet5_small_arc2_30_legacy_metadata_confidence_5k

RUN_REPORT_PATH="$(find run_logs -maxdepth 1 -type f -name 'run_*.json' -newermt "$RUN_STARTED_AT" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
if [[ -z "$RUN_REPORT_PATH" ]]; then
  echo "Evaluation completed but no detailed run JSON was created after ${RUN_STARTED_AT}" >&2
  exit 1
fi

.venv/bin/python scripts/analyze_codet5_legacy_metadata.py \
  --report "$RUN_REPORT_PATH" \
  --solutions "$SOLUTIONS_PATH" \
  --output "$SWEEP_OUTPUT" \
  --top 40

printf '[%s] Confidence capture and post-hoc sweep completed. Report=%s Sweep=%s\n' \
  "$(date -Is)" "$RUN_REPORT_PATH" "$SWEEP_OUTPUT"
