#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
cd "$ROOT_DIR"

SWEEP_STAMP="${SWEEP_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
START_MODEL="${START_MODEL:-/kaggle/input/codet5_small}"
HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json"
ARC2_SOLUTIONS="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json"
HOLDOUT_IDS_FILE="$HOLDOUT_DIR/holdout_ids.txt"
HOLD_FILE="${HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="codet5_arc2_holdout30_component_sweep_20k_10k:${SWEEP_STAMP}:$$"
SWEEP_PREFIX="codet5_arc2_holdout30_component_sweep_20000_10000_${SWEEP_STAMP}"
SWEEP_CASES="${SWEEP_CASES:-baseline,diffmap,grid,grid_diffmap}"
RUN_LOG="${RUN_LOG:-run_logs/${SWEEP_PREFIX}.log}"
SUMMARY_JSON="test_reports/${SWEEP_PREFIX}_summary.json"
SUMMARY_MD="test_reports/${SWEEP_PREFIX}_summary.md"
HOLD_ACQUIRED=false
REPORT_ARGS=()

mkdir -p "$(dirname "$RUN_LOG")" "$(dirname "$HOLD_FILE")"
exec > >(tee -a "$RUN_LOG") 2>&1

require_file() {
  if [[ ! -s "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 1
  fi
}

cleanup() {
  if [[ "$HOLD_ACQUIRED" == true ]] && [[ -f "$HOLD_FILE" ]] && grep -Fqx "$HOLD_TOKEN" "$HOLD_FILE"; then
    rm -f "$HOLD_FILE"
    printf '[%s] Removed GPU hold file: %s\n' "$(date -Is)" "$HOLD_FILE"
  fi
}
trap cleanup EXIT INT TERM

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

acquire_gpu_hold() {
  while true; do
    local pids
    pids="$(gpu_pids)"
    if [[ -n "$pids" ]]; then
      printf '[%s] GPU busy with PIDs: %s\n' "$(date -Is)" "$(echo "$pids" | tr '\n' ' ')"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if [[ -e "$HOLD_FILE" ]]; then
      printf '[%s] GPU is free but hold exists; waiting: %s\n' "$(date -Is)" "$HOLD_FILE"
      sleep "$WAIT_INTERVAL"
      continue
    fi
    if (set -o noclobber; printf '%s\n' "$HOLD_TOKEN" > "$HOLD_FILE") 2>/dev/null; then
      HOLD_ACQUIRED=true
      if [[ -z "$(gpu_pids)" ]]; then
        printf '[%s] Acquired GPU hold: %s\n' "$(date -Is)" "$HOLD_FILE"
        return
      fi
      cleanup
      HOLD_ACQUIRED=false
    fi
    sleep "$WAIT_INTERVAL"
  done
}

resolve_report() {
  local prefix="$1"
  find test_reports -maxdepth 1 -type f -name "${prefix}_*.json" -printf '%T@ %p\n' \
    | sort -nr | head -n 1 | cut -d' ' -f2-
}

run_case() {
  local case_name="$1"
  local difference_enabled="$2"
  local grid_enabled="$3"
  local rerank_enabled="$4"
  local report_prefix="${SWEEP_PREFIX}_${case_name}"
  local reload_path="./model_fine_tuned_arc2_holdout30_${case_name}_${SWEEP_STAMP}"
  local report_path

  report_path="$(resolve_report "$report_prefix")"
  if [[ -n "$report_path" ]]; then
    printf '[%s] Reusing completed %s report: %s\n' "$(date -Is)" "$case_name" "$report_path"
    REPORT_ARGS+=(--report "${case_name}=${report_path}")
    return
  fi

  printf '[%s] Starting %s: difference_map=%s grid_features=%s grid_rerank=%s\n' \
    "$(date -Is)" "$case_name" "$difference_enabled" "$grid_enabled" "$rerank_enabled"

  env \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 \
    PYTHONPATH="$ROOT_DIR" \
    MODEL_CONFIG_MODULES=codet5_small \
    DATA_PATH="$ARC2_DATA" \
    ARC_DATA_PATH="$ARC2_DATA" \
    SOLUTIONS_PATH="$ARC2_SOLUTIONS" \
    TEST_MODE=1 \
    DETECT_TEST_MODE_ID=false \
    ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_SAMPLE_SEED=42 \
    TEST_MODE_TASK_IDS="$HOLDOUT_IDS" \
    TEST_MODE_NUM_TASKS=30 \
    TOTAL_TIME_MINUTES=720 \
    BUFFER_TIME_MINUTES=10 \
    SE=1 \
    GROUP_SIZE=50 \
    GLOBAL_TTT_ENABLED=true \
    TEST_MODE_TTT_ITEMS=20000 \
    TEST_MODE_INFERENCE_ITEMS=10000 \
    CODET5_SMALL_MODEL_PATH="$START_MODEL" \
    CODET5_TRAINING_SEED=42 \
    PRESERVE_FINETUNED_MODEL=true \
    RELOAD_PATH="$reload_path" \
    CODET5_SELF_TTT_ENABLED=false \
    CODET5_EVAL_BATCH_SIZE=16 \
    CODET5_PREVIEW_INTERVAL_BATCHES=0 \
    CODET5_LBR_ENABLED=0 \
    CODET5_GENERATION_MODE=standard \
    CODET5_LBR_STRICT_CACHE=0 \
    CODET5_DIFFERENCE_MAP_ENABLED="$difference_enabled" \
    CODET5_DIFFERENCE_MAP_LOSS_WEIGHT=0.2 \
    CODET5_DIFFERENCE_MAP_POSITIVE_WEIGHT=2.0 \
    CODET5_DIFFERENCE_MAP_HEAD_DIM=128 \
    CODET5_DIFFERENCE_MAP_DROPOUT=0.0 \
    CODET5_GRID_FEATURES_ENABLED="$grid_enabled" \
    CODET5_GRID_FEATURES_LOSS_WEIGHT=0.2 \
    CODET5_GRID_FEATURES_HEAD_DIM=256 \
    CODET5_GRID_FEATURES_DROPOUT=0.0 \
    CODET5_GRID_FEATURE_RERANK_ENABLED="$rerank_enabled" \
    CODET5_GRID_FEATURE_DIMENSION_MASS=0.995 \
    CODET5_GRID_FEATURE_HARD_DIMENSIONS=true \
    CODET5_LEGACY_METADATA_ENABLED=true \
    CODET5_LEGACY_METADATA_CAPTURE_TOKEN_CONFIDENCE=false \
    CODET5_LEGACY_METADATA_RERANK_ENABLED=false \
    CODET5_LEGACY_METADATA_HARD_FILTER=false \
    CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false \
    CODET5_SYMBOLIC_FILTERS_ENABLED=false \
    SIDECARRANK_AIRV_ENABLED=false \
    .venv/bin/python -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$report_prefix" \
      --title "CodeT5 small ARC2 holdout30 component sweep: ${case_name}, 20k TTT 10k AIRV" \
      --run-title "codet5_small_arc2_holdout30_${case_name}_20k_10k"

  report_path="$(resolve_report "$report_prefix")"
  if [[ -z "$report_path" ]]; then
    echo "Completed $case_name but could not find report with prefix $report_prefix" >&2
    exit 1
  fi
  REPORT_ARGS+=(--report "${case_name}=${report_path}")
  printf '[%s] Completed %s: %s\n' "$(date -Is)" "$case_name" "$report_path"
}

case_selected() {
  local case_name="$1"
  [[ ",${SWEEP_CASES}," == *",${case_name},"* ]]
}

require_file "$START_MODEL/pytorch_model.bin"
require_file "$START_MODEL/config.json"
require_file "$ARC2_DATA"
require_file "$ARC2_SOLUTIONS"
require_file "$HOLDOUT_IDS_FILE"

HOLDOUT_IDS="$(paste -sd, "$HOLDOUT_IDS_FILE")"
HOLDOUT_COUNT="$(wc -l < "$HOLDOUT_IDS_FILE")"
if [[ "$HOLDOUT_COUNT" -ne 30 ]]; then
  echo "Expected 30 fixed holdout IDs, found $HOLDOUT_COUNT" >&2
  exit 1
fi

RESOLVED_DATASET="$(env ARC_DATA_PATH="$ARC2_DATA" DATA_PATH="$ARC2_DATA" .venv/bin/python -c 'from src.modules.config.paths import get_data_path; print(get_data_path())')"
if [[ "$(realpath "$RESOLVED_DATASET")" != "$(realpath "$ARC2_DATA")" ]]; then
  echo "Dataset resolution mismatch: requested=$ARC2_DATA resolved=$RESOLVED_DATASET" >&2
  exit 1
fi

printf '[%s] Queued matched CodeT5 ARC2 holdout30 component sweep.\n' "$(date -Is)"
printf '[%s] Arms: %s. TTT=20000 AIRV=10000 seed=42.\n' "$(date -Is)" "$SWEEP_CASES"
acquire_gpu_hold

case_selected baseline && run_case baseline false false false
case_selected diffmap && run_case diffmap true false false
case_selected grid && run_case grid false true true
case_selected grid_diffmap && run_case grid_diffmap true true true

if case_selected baseline; then
  .venv/bin/python scripts/summarize_codet5_component_sweep.py \
    "${REPORT_ARGS[@]}" \
    --output-json "$SUMMARY_JSON" \
    --output-markdown "$SUMMARY_MD"
  printf '[%s] Sweep completed. Summary: %s\n' "$(date -Is)" "$SUMMARY_MD"
else
  printf '[%s] Selected arm(s) completed; no baseline-relative summary requested.\n' "$(date -Is)"
fi
