#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${SIDECARRANK_AIRV_QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
WAIT_FOR_PID="${WAIT_FOR_PID:-1017384}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/sidecarrank_airv_queue_${STAMP}}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/sidecarrank_airv_queue_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] SidecarRank-AIRV queue started"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "run_root=$RUN_ROOT"
echo "master_log=$MASTER_LOG"
echo "wait_for_pid=$WAIT_FOR_PID"

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export TEST_MODE="${TEST_MODE:-1}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS=""
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export SE="${SE:-1}"
export GROUP_SIZE="${GROUP_SIZE:-}"
export SIDECARRANK_AIRV_ENABLED="true"
export SIDECARRANK_POLICY="${SIDECARRANK_POLICY:-sidecarrank_airv}"
export SIDECARRANK_FILTER="${SIDECARRANK_FILTER:-symbolic}"
export SIDECARRANK_MODE="${SIDECARRANK_MODE:-symbolic_vote}"
export SIDECARRANK_TOP_SIMILARITY_K="${SIDECARRANK_TOP_SIMILARITY_K:-16}"
export SIDECARRANK_FEATURE_LIMIT="${SIDECARRANK_FEATURE_LIMIT:-0}"
export CODET5_CONSENSUS_VERBOSE="${CODET5_CONSENSUS_VERBOSE:-true}"
export CODET5_CONSENSUS_LOG_TASK_LIMIT="${CODET5_CONSENSUS_LOG_TASK_LIMIT:-40}"
export CODET5_CONSENSUS_SCORE_IF_SOLUTIONS="${CODET5_CONSENSUS_SCORE_IF_SOLUTIONS:-true}"
export CODET5_USE_MIXED_PRECISION_INFERENCE="${CODET5_USE_MIXED_PRECISION_INFERENCE:-true}"
export CODET5_PREVIEW_INTERVAL_BATCHES="${CODET5_PREVIEW_INTERVAL_BATCHES:-5}"
export CODET5_PREVIEW_MAX_SAMPLES="${CODET5_PREVIEW_MAX_SAMPLES:-1}"
export CODET5_PREVIEW_SHOW_TERMINAL_GRID="${CODET5_PREVIEW_SHOW_TERMINAL_GRID:-false}"

wait_for_existing_pid() {
  local pid="$1"
  if [[ -z "$pid" || "$pid" == "0" ]]; then
    echo "[$(date -Is)] No wait PID configured; starting immediately"
    return 0
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "[$(date -Is)] Wait PID $pid is not running; starting immediately"
    return 0
  fi
  echo "[$(date -Is)] Waiting for PID $pid to finish before queued runs"
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
  echo "[$(date -Is)] PID $pid finished; starting queued runs"
}

run_phase() {
  local label="$1"
  local module="$2"
  local title="$3"
  local run_title="$4"
  local data_path="$5"
  local num_tasks="$6"
  local ttt_items="$7"
  local inference_items="$8"
  local reload_path="$9"
  local eval_batch_size="${10}"

  local report_prefix="${label}_${STAMP}"
  local run_log="logs/${report_prefix}.log"
  echo "[$(date -Is)] Starting ${label}"
  echo "module=${module}"
  echo "data_path=${data_path}"
  echo "test_mode_num_tasks=${num_tasks}"
  echo "ttt_items=${ttt_items}"
  echo "inference_items=${inference_items}"
  echo "eval_batch_size=${eval_batch_size}"
  echo "reload_path=${reload_path}"
  echo "report_prefix=${report_prefix}"
  echo "run_log=${run_log}"

  if [[ -e "$reload_path" ]]; then
    echo "[$(date -Is)] Refusing to overwrite existing RELOAD_PATH=$reload_path" >&2
    return 2
  fi

  set +e
  (
    export MODEL_CONFIG_MODULES="$module"
    export DATA_PATH="$data_path"
    export ARC_DATA_PATH="$data_path"
    export TEST_MODE_NUM_TASKS="$num_tasks"
    export TEST_MODE_TTT_ITEMS="$ttt_items"
    export TEST_MODE_INFERENCE_ITEMS="$inference_items"
    export CODET5_AIRV_GIOTTO_TTT_ITEMS="$ttt_items"
    export CODET5_AIRV_GIOTTO_INFERENCE_ITEMS="$inference_items"
    export CODET5_AIRV_GIOTTO_TRAIN_EPOCHS="${CODET5_AIRV_GIOTTO_TRAIN_EPOCHS:-1}"
    export CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS="${CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS:-true}"
    export CODET5_SELF_TTT_ENABLED="${CODET5_SELF_TTT_ENABLED:-false}"
    export CODET5_EVAL_BATCH_SIZE="$eval_batch_size"
    export CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE="$eval_batch_size"
    export RELOAD_PATH="$reload_path"
    export PRESERVE_FINETUNED_MODEL="${PRESERVE_FINETUNED_MODEL:-true}"

    "$PYTHON_BIN" -m src.main_implicit_grid_search \
      --report-prefix "$report_prefix" \
      --title "$title" \
      --run-title "$run_title" \
      2>&1 | tee "$run_log"
  )
  local status="$?"
  set -e
  echo "[$(date -Is)] Finished ${label} with status ${status}"
  return "$status"
}

resolve_small_model() {
  local model_path="${CODET5_SMALL_BASE_MODEL_PATH:-/kaggle/input/codet5_small}"
  if [[ ! -d "$model_path" ]]; then
    model_path="${CODET5_SMALL_MODEL_PATH_FALLBACK:-Salesforce/codet5-small}"
  fi
  export CODET5_SMALL_MODEL_PATH="$model_path"
  echo "[$(date -Is)] CodeT5-small model path: $CODET5_SMALL_MODEL_PATH"
}

resolve_large_model() {
  local model_path="${CODET5_LARGE_BASE_MODEL_PATH:-/kaggle/input/codet5-large}"
  if [[ ! -d "$model_path" ]]; then
    model_path="${CODET5_LARGE_MODEL_PATH_FALLBACK:-Salesforce/codet5-large}"
  fi
  export CODET5_LARGE_MODEL_PATH="$model_path"
  echo "[$(date -Is)] CodeT5-large model path: $CODET5_LARGE_MODEL_PATH"
}

wait_for_existing_pid "$WAIT_FOR_PID"

resolve_small_model
run_phase \
  "codet5_small_sidecarrank_airv_hard100" \
  "src.modules.config.model_configs.codet5_small_airv_giotto_decode" \
  "CodeT5 small SidecarRank-AIRV ARC 1.5 hard100, 70k TTT, 30k AIRV inference" \
  "codet5_small_sidecarrank_airv_hard100_70k30k" \
  "$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json" \
  "100" \
  "${SIDECARRANK_HARD100_TTT_ITEMS:-70000}" \
  "${SIDECARRANK_HARD100_INFERENCE_ITEMS:-30000}" \
  "$RUN_ROOT/codet5_small_hard100_model_fine_tuned" \
  "${SIDECARRANK_SMALL_EVAL_BATCH_SIZE:-100}"

resolve_large_model
run_phase \
  "codet5_large_sidecarrank_airv_arc2eval" \
  "src.modules.config.model_configs.codet5_large" \
  "CodeT5 large SidecarRank-AIRV ARC2 eval, 40k TTT, 5k AIRV inference" \
  "codet5_large_sidecarrank_airv_arc2eval_40k5k" \
  "$ROOT_DIR/data/arc-agi-2_evaluation_challenges.json" \
  "120" \
  "${SIDECARRANK_ARC2_TTT_ITEMS:-40000}" \
  "${SIDECARRANK_ARC2_INFERENCE_ITEMS:-5000}" \
  "$RUN_ROOT/codet5_large_arc2eval_model_fine_tuned" \
  "${SIDECARRANK_LARGE_EVAL_BATCH_SIZE:-8}"

echo "[$(date -Is)] SidecarRank-AIRV queue complete"
