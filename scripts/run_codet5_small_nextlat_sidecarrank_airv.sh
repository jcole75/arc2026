#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${NEXTLAT_SIDECARRANK_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/codet5_small_nextlat_sidecarrank_airv_${STAMP}}"
WAIT_FOR_PID="${WAIT_FOR_PID:-}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/codet5_small_nextlat_sidecarrank_airv_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] CodeT5-small NextLat SidecarRank-AIRV run"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "run_root=$RUN_ROOT"
echo "master_log=$MASTER_LOG"
echo "wait_for_pid=${WAIT_FOR_PID:-<none>}"

if [[ -n "$WAIT_FOR_PID" && "$WAIT_FOR_PID" != "0" ]]; then
  if kill -0 "$WAIT_FOR_PID" 2>/dev/null; then
    echo "[$(date -Is)] Waiting for PID $WAIT_FOR_PID"
    while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
      sleep 60
    done
  fi
fi

MODEL_PATH="${CODET5_SMALL_BASE_MODEL_PATH:-/kaggle/input/codet5_small}"
if [[ ! -d "$MODEL_PATH" ]]; then
  MODEL_PATH="${CODET5_SMALL_MODEL_PATH_FALLBACK:-Salesforce/codet5-small}"
fi

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-1}"
export TEST_MODE="${TEST_MODE:-1}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-100}"
export TEST_MODE_TTT_ITEMS="${TEST_MODE_TTT_ITEMS:-${SIDECARRANK_HARD100_TTT_ITEMS:-70000}}"
export TEST_MODE_INFERENCE_ITEMS="${TEST_MODE_INFERENCE_ITEMS:-${SIDECARRANK_HARD100_INFERENCE_ITEMS:-30000}}"
export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export SE="${SE:-1}"
export GROUP_SIZE="${GROUP_SIZE:-}"
export MODEL_CONFIG_MODULES="${MODEL_CONFIG_MODULES:-src.modules.config.model_configs.codet5_small_airv_giotto_decode}"
export CODET5_SMALL_MODEL_PATH="$MODEL_PATH"
export RELOAD_PATH="${RELOAD_PATH:-$RUN_ROOT/model_fine_tuned}"
export PRESERVE_FINETUNED_MODEL="${PRESERVE_FINETUNED_MODEL:-true}"

export SIDECARRANK_AIRV_ENABLED="${SIDECARRANK_AIRV_ENABLED:-true}"
export SIDECARRANK_POLICY="${SIDECARRANK_POLICY:-sidecarrank_airv}"
export SIDECARRANK_FILTER="${SIDECARRANK_FILTER:-symbolic}"
export SIDECARRANK_MODE="${SIDECARRANK_MODE:-symbolic_vote}"
export SIDECARRANK_TOP_SIMILARITY_K="${SIDECARRANK_TOP_SIMILARITY_K:-16}"
export SIDECARRANK_FEATURE_LIMIT="${SIDECARRANK_FEATURE_LIMIT:-0}"
export CODET5_CONSENSUS_VERBOSE="${CODET5_CONSENSUS_VERBOSE:-true}"
export CODET5_CONSENSUS_LOG_TASK_LIMIT="${CODET5_CONSENSUS_LOG_TASK_LIMIT:-40}"
export CODET5_CONSENSUS_SCORE_IF_SOLUTIONS="${CODET5_CONSENSUS_SCORE_IF_SOLUTIONS:-true}"

export CODET5_AIRV_GIOTTO_TTT_ITEMS="$TEST_MODE_TTT_ITEMS"
export CODET5_AIRV_GIOTTO_INFERENCE_ITEMS="$TEST_MODE_INFERENCE_ITEMS"
export CODET5_AIRV_GIOTTO_TRAIN_EPOCHS="${CODET5_AIRV_GIOTTO_TRAIN_EPOCHS:-1}"
export CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS="${CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS:-true}"
export CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE="${CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE:-${CODET5_EVAL_BATCH_SIZE:-100}}"
export CODET5_EVAL_BATCH_SIZE="$CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE"
export CODET5_SELF_TTT_ENABLED="${CODET5_SELF_TTT_ENABLED:-false}"

export CODET5_NEXTLAT_ENABLED="${CODET5_NEXTLAT_ENABLED:-true}"
export CODET5_NEXTLAT_HORIZON="${CODET5_NEXTLAT_HORIZON:-1}"
export CODET5_NEXTLAT_LAMBDA_H="${CODET5_NEXTLAT_LAMBDA_H:-0.25}"
export CODET5_NEXTLAT_USE_KL="${CODET5_NEXTLAT_USE_KL:-false}"
export CODET5_NEXTLAT_LAMBDA_KL="${CODET5_NEXTLAT_LAMBDA_KL:-0.0}"
export CODET5_NEXTLAT_KL_TEMPERATURE="${CODET5_NEXTLAT_KL_TEMPERATURE:-1.0}"
export CODET5_NEXTLAT_MLP_HIDDEN_MULT="${CODET5_NEXTLAT_MLP_HIDDEN_MULT:-1.0}"
export CODET5_NEXTLAT_DROPOUT="${CODET5_NEXTLAT_DROPOUT:-0.0}"

REPORT_PREFIX="codet5_small_nextlat_sidecarrank_airv_hard100_${STAMP}"
RUN_LOG="logs/${REPORT_PREFIX}.log"

echo "model_path=$CODET5_SMALL_MODEL_PATH"
echo "module=$MODEL_CONFIG_MODULES"
echo "data_path=$DATA_PATH"
echo "tasks=$TEST_MODE_NUM_TASKS ttt_items=$TEST_MODE_TTT_ITEMS inference_items=$TEST_MODE_INFERENCE_ITEMS"
echo "nextlat=horizon=$CODET5_NEXTLAT_HORIZON lambda_h=$CODET5_NEXTLAT_LAMBDA_H use_kl=$CODET5_NEXTLAT_USE_KL mlp_mult=$CODET5_NEXTLAT_MLP_HIDDEN_MULT"
echo "eval_batch_size=$CODET5_EVAL_BATCH_SIZE"
echo "reload_path=$RELOAD_PATH"
echo "report_prefix=$REPORT_PREFIX"
echo "run_log=$RUN_LOG"

"$PYTHON_BIN" -m src.main_implicit_grid_search \
  --report-prefix "$REPORT_PREFIX" \
  --title "CodeT5 small NextLat SidecarRank-AIRV ARC 1.5 hard100" \
  --run-title "codet5_small_nextlat_sidecarrank_airv_hard100_${TEST_MODE_TTT_ITEMS}ttt_${TEST_MODE_INFERENCE_ITEMS}airv" \
  2>&1 | tee "$RUN_LOG"

echo "[$(date -Is)] CodeT5-small NextLat SidecarRank-AIRV run complete"
