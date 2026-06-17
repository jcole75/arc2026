#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${NEXTLAT_CE_FULL100_COMPARE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/codet5_small_nextlat_ce_full100_compare_${STAMP}}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/codet5_small_nextlat_ce_full100_compare_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] CodeT5-small full100 CE vs CE+NextLat comparison"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "run_root=$RUN_ROOT"
echo "master_log=$MASTER_LOG"

MODEL_PATH="${CODET5_SMALL_BASE_MODEL_PATH:-/kaggle/input/codet5_small}"
if [[ ! -d "$MODEL_PATH" ]]; then
  MODEL_PATH="${CODET5_SMALL_MODEL_PATH_FALLBACK:-Salesforce/codet5-small}"
fi

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-1}"
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS="${ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS:-true}"
export TEST_MODE="${TEST_MODE:-1}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-100}"
export TEST_MODE_INFERENCE_ITEMS="${TEST_MODE_INFERENCE_ITEMS:-30000}"
export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export SE="${SE:-1}"
export GROUP_SIZE="${GROUP_SIZE:-}"
export MODEL_CONFIG_MODULES="${MODEL_CONFIG_MODULES:-src.modules.config.model_configs.codet5_small_nextlat_ce_full100_compare}"
export CODET5_SMALL_MODEL_PATH="$MODEL_PATH"
export RELOAD_PATH="${RELOAD_PATH:-$RUN_ROOT/model_fine_tuned}"
export PRESERVE_FINETUNED_MODEL="${PRESERVE_FINETUNED_MODEL:-false}"

export SIDECARRANK_AIRV_ENABLED="${SIDECARRANK_AIRV_ENABLED:-true}"
export SIDECARRANK_POLICY="${SIDECARRANK_POLICY:-sidecarrank_airv}"
export SIDECARRANK_FILTER="${SIDECARRANK_FILTER:-symbolic}"
export SIDECARRANK_MODE="${SIDECARRANK_MODE:-symbolic_vote}"
export SIDECARRANK_TOP_SIMILARITY_K="${SIDECARRANK_TOP_SIMILARITY_K:-16}"
export SIDECARRANK_FEATURE_LIMIT="${SIDECARRANK_FEATURE_LIMIT:-0}"
export CODET5_CONSENSUS_VERBOSE="${CODET5_CONSENSUS_VERBOSE:-true}"
export CODET5_CONSENSUS_LOG_TASK_LIMIT="${CODET5_CONSENSUS_LOG_TASK_LIMIT:-20}"
export CODET5_CONSENSUS_SCORE_IF_SOLUTIONS="${CODET5_CONSENSUS_SCORE_IF_SOLUTIONS:-true}"

export CODET5_AIRV_GIOTTO_TRAIN_EPOCHS="${CODET5_AIRV_GIOTTO_TRAIN_EPOCHS:-1}"
export CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS="${CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS:-true}"
export CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE="${CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE:-${CODET5_EVAL_BATCH_SIZE:-100}}"
export CODET5_EVAL_BATCH_SIZE="$CODET5_AIRV_GIOTTO_EVAL_BATCH_SIZE"
export CODET5_SELF_TTT_ENABLED="${CODET5_SELF_TTT_ENABLED:-false}"
export CODET5_NEXTLAT_FULL100_TTT_ITEMS="${CODET5_NEXTLAT_FULL100_TTT_ITEMS:-20000}"
export CODET5_NEXTLAT_FULL100_INFERENCE_ITEMS="${CODET5_NEXTLAT_FULL100_INFERENCE_ITEMS:-$TEST_MODE_INFERENCE_ITEMS}"
export CODET5_NEXTLAT_FULL100_LAMBDA_H="${CODET5_NEXTLAT_FULL100_LAMBDA_H:-0.003}"

REPORT_PREFIX="codet5_small_nextlat_ce_full100_compare_${STAMP}"
RUN_LOG="logs/${REPORT_PREFIX}.log"

echo "model_path=$CODET5_SMALL_MODEL_PATH"
echo "module=$MODEL_CONFIG_MODULES"
echo "data_path=$DATA_PATH"
echo "task_ids=${TEST_MODE_TASK_IDS:-<full100>}"
echo "num_tasks=$TEST_MODE_NUM_TASKS"
echo "ttt_items=$CODET5_NEXTLAT_FULL100_TTT_ITEMS"
echo "inference_items=$CODET5_NEXTLAT_FULL100_INFERENCE_ITEMS"
echo "nextlat_lambda_h=$CODET5_NEXTLAT_FULL100_LAMBDA_H"
echo "eval_batch_size=$CODET5_EVAL_BATCH_SIZE"
echo "reload_path=$RELOAD_PATH"
echo "report_prefix=$REPORT_PREFIX"
echo "run_log=$RUN_LOG"

"$PYTHON_BIN" -m src.main_implicit_grid_search \
  --report-prefix "$REPORT_PREFIX" \
  --title "CodeT5 small SidecarRank-AIRV full100 CE vs CE+NextLat" \
  --run-title "codet5_small_nextlat_ce_full100_compare_combo{combo_id}" \
  2>&1 | tee "$RUN_LOG"

echo "[$(date -Is)] CodeT5-small full100 CE vs CE+NextLat comparison complete"
