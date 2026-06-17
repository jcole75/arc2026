#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${CODET5_AIRV_GIOTTO_DECODE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_${STAMP}}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/codet5_small_airv_vs_giotto_decode_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] CodeT5-small AIRV vs Giotto decode run started"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "run_root=$RUN_ROOT"
echo "master_log=$MASTER_LOG"

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TEST_MODE="${TEST_MODE:-1}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-100}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS=""
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export SE="1"
export GROUP_SIZE=""

export TEST_MODE_TTT_ITEMS="${TEST_MODE_TTT_ITEMS:-70000}"
export TEST_MODE_INFERENCE_ITEMS="${TEST_MODE_INFERENCE_ITEMS:-30000}"
export CODET5_AIRV_GIOTTO_TTT_ITEMS="${CODET5_AIRV_GIOTTO_TTT_ITEMS:-$TEST_MODE_TTT_ITEMS}"
export CODET5_AIRV_GIOTTO_INFERENCE_ITEMS="${CODET5_AIRV_GIOTTO_INFERENCE_ITEMS:-$TEST_MODE_INFERENCE_ITEMS}"
export CODET5_AIRV_GIOTTO_TRAIN_EPOCHS="${CODET5_AIRV_GIOTTO_TRAIN_EPOCHS:-1}"
export CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS="${CODET5_AIRV_GIOTTO_DEDUPLICATE_TTT_KEYS:-true}"
export CODET5_SELF_TTT_ENABLED="${CODET5_SELF_TTT_ENABLED:-false}"
export CODET5_USE_MIXED_PRECISION_INFERENCE="${CODET5_USE_MIXED_PRECISION_INFERENCE:-true}"
export CODET5_EVAL_BATCH_SIZE="${CODET5_EVAL_BATCH_SIZE:-100}"

CODET5_SMALL_BASE_MODEL_PATH="${CODET5_SMALL_BASE_MODEL_PATH:-/kaggle/input/codet5_small}"
if [[ ! -d "$CODET5_SMALL_BASE_MODEL_PATH" ]]; then
  CODET5_SMALL_BASE_MODEL_PATH="${CODET5_SMALL_BASE_MODEL_PATH_FALLBACK:-Salesforce/codet5-small}"
fi
export CODET5_SMALL_MODEL_PATH="$CODET5_SMALL_BASE_MODEL_PATH"

export RELOAD_PATH="$RUN_ROOT/model_fine_tuned"
export PRESERVE_FINETUNED_MODEL="true"
if [[ -e "$RELOAD_PATH" ]]; then
  echo "[$(date -Is)] Refusing to overwrite existing RELOAD_PATH=$RELOAD_PATH" >&2
  exit 2
fi

run_phase() {
  local label="$1"
  local module="$2"
  local title="$3"
  local run_title="$4"
  local report_prefix="${label}_${STAMP}"
  local run_log="logs/${report_prefix}.log"

  echo "[$(date -Is)] Starting ${label}"
  echo "module=${module}"
  echo "report_prefix=${report_prefix}"
  echo "run_log=${run_log}"
  export MODEL_CONFIG_MODULES="$module"

  set +e
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "$report_prefix" \
    --title "$title" \
    --run-title "$run_title" \
    2>&1 | tee "$run_log"
  local status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished ${label} with status ${status}"
  return "$status"
}

run_phase \
  "codet5_small_airv70k30k_hard100" \
  "src.modules.config.model_configs.codet5_small_airv_giotto_decode" \
  "CodeT5 small normal AIRV hard100, 70k TTT, 30k AIRV inference" \
  "codet5_small_airv70k30k_hard100_saved_ttt"

if [[ ! -d "$RELOAD_PATH" ]]; then
  echo "[$(date -Is)] AIRV phase did not leave a saved model at $RELOAD_PATH" >&2
  exit 3
fi

echo "[$(date -Is)] Saved TTT model ready: $RELOAD_PATH"
find "$RELOAD_PATH" -maxdepth 1 -type f -printf "  %f\n" | sort | head -40

export CODET5_SMALL_MODEL_PATH="$RELOAD_PATH"
export CODET5_GIOTTO_SKIP_TASK_TTT="true"
export CODET5_GIOTTO_MAX_INPUT_LENGTH="${CODET5_GIOTTO_MAX_INPUT_LENGTH:-4096}"
export CODET5_GIOTTO_MAX_TARGET_LENGTH="${CODET5_GIOTTO_MAX_TARGET_LENGTH:-1000}"
export CODET5_GIOTTO_MAX_GENERATION_LENGTH="${CODET5_GIOTTO_MAX_GENERATION_LENGTH:-1000}"
export CODET5_GIOTTO_USE_MIXED_PRECISION_INFERENCE="${CODET5_GIOTTO_USE_MIXED_PRECISION_INFERENCE:-true}"
export CODET5_GIOTTO_EVAL_BATCH_SIZE="${CODET5_GIOTTO_EVAL_BATCH_SIZE:-16}"
export CODET5_GIOTTO_USE_DYNAMIC_BATCHING="${CODET5_GIOTTO_USE_DYNAMIC_BATCHING:-true}"
export CODET5_GIOTTO_MAX_TOKENS_PER_BATCH="${CODET5_GIOTTO_MAX_TOKENS_PER_BATCH:-65536}"
export CODET5_GIOTTO_MAX_BATCH_SIZE="${CODET5_GIOTTO_MAX_BATCH_SIZE:-64}"
export CODET5_GIOTTO_OOM_BACKOFF_FACTOR="${CODET5_GIOTTO_OOM_BACKOFF_FACTOR:-0.9}"
DEFAULT_GIOTTO_VIEWS=$(( (CODET5_AIRV_GIOTTO_INFERENCE_ITEMS + TEST_MODE_NUM_TASKS - 1) / TEST_MODE_NUM_TASKS ))
DEFAULT_GIOTTO_BEAM_SIZE=4
DEFAULT_GIOTTO_CANDIDATE_POOL=$(( DEFAULT_GIOTTO_VIEWS * DEFAULT_GIOTTO_BEAM_SIZE ))
export CODET5_GIOTTO_GENERATION_NUM_VIEWS="${CODET5_GIOTTO_GENERATION_NUM_VIEWS:-$DEFAULT_GIOTTO_VIEWS}"
export CODET5_GIOTTO_GENERATION_BEAM_SIZE="${CODET5_GIOTTO_GENERATION_BEAM_SIZE:-$DEFAULT_GIOTTO_BEAM_SIZE}"
export CODET5_GIOTTO_RETURN_TOP_K="${CODET5_GIOTTO_RETURN_TOP_K:-2}"
export CODET5_GIOTTO_CANDIDATE_POOL_TOP_K="${CODET5_GIOTTO_CANDIDATE_POOL_TOP_K:-$DEFAULT_GIOTTO_CANDIDATE_POOL}"
export CODET5_GIOTTO_SCORING_CANDIDATE_LIMIT="${CODET5_GIOTTO_SCORING_CANDIDATE_LIMIT:-0}"
export CODET5_GIOTTO_SCORING_TRAVERSALS="${CODET5_GIOTTO_SCORING_TRAVERSALS:-row_by_row}"
export CODET5_GIOTTO_SCORING_USE_D4="${CODET5_GIOTTO_SCORING_USE_D4:-true}"
export CODET5_GIOTTO_SCORING_BATCH_SIZE="${CODET5_GIOTTO_SCORING_BATCH_SIZE:-64}"
export CODET5_GIOTTO_SCORING_MAX_TOKENS_PER_BATCH="${CODET5_GIOTTO_SCORING_MAX_TOKENS_PER_BATCH:-60000}"
export CODET5_GIOTTO_SCORING_OOM_BACKOFF_FACTOR="${CODET5_GIOTTO_SCORING_OOM_BACKOFF_FACTOR:-0.9}"
export CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K="${CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K:-4}"
export CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES="${CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES:-occurrence}"
export CODET5_GIOTTO_TTT_USE_ALL_D4="${CODET5_GIOTTO_TTT_USE_ALL_D4:-true}"
export CODET5_GIOTTO_TTT_COLOR_PERMUTATIONS="${CODET5_GIOTTO_TTT_COLOR_PERMUTATIONS:-3}"
export CODET5_GIOTTO_TTT_DEMO_REORDERS="${CODET5_GIOTTO_TTT_DEMO_REORDERS:-3}"
export CODET5_GIOTTO_MAX_SUPPORT_PAIRS="${CODET5_GIOTTO_MAX_SUPPORT_PAIRS:-0}"
export CODET5_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS="${CODET5_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS:-0}"
export CODET5_GIOTTO_TTT_MAX_SUPPORT_PAIRS="${CODET5_GIOTTO_TTT_MAX_SUPPORT_PAIRS:-0}"
export CODET5_GIOTTO_FORCE_SINGLE_WORKER="${CODET5_GIOTTO_FORCE_SINGLE_WORKER:-true}"
export CODET5_GIOTTO_DISABLE_TASK_SHARDING="${CODET5_GIOTTO_DISABLE_TASK_SHARDING:-true}"
export CODET5_GIOTTO_NUM_PROCS="${CODET5_GIOTTO_NUM_PROCS:-0}"

run_phase \
  "codet5_small_savedttt_giotto_decode_hard100" \
  "src.modules.config.model_configs.codet5_small_giotto" \
  "CodeT5 small saved-TTT Giotto decode-only hard100" \
  "codet5_small_saved_ttt_giotto_decode_hard100_matched_budget"

echo "[$(date -Is)] Reports written:"
ls -1t test_reports/codet5_small_airv70k30k_hard100_${STAMP}* test_reports/codet5_small_savedttt_giotto_decode_hard100_${STAMP}* 2>/dev/null || true
echo "[$(date -Is)] CodeT5-small AIRV vs Giotto decode run complete"
