#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${CODET5_TTT_AIRV_ANCHOR_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/codet5_small_ttt_airv_missing_anchors_${STAMP}}"
WAIT_SESSION="${WAIT_SESSION:-}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/codet5_small_ttt_airv_missing_anchors_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] CodeT5-small missing TTT/AIRV anchor queue"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "run_root=$RUN_ROOT"
echo "master_log=$MASTER_LOG"
echo "wait_session=${WAIT_SESSION:-<none>}"

if [[ -n "$WAIT_SESSION" ]]; then
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session '$WAIT_SESSION' to finish..."
    sleep "${WAIT_POLL_SECONDS:-300}"
  done
fi

BASE_MODEL="${CODET5_SMALL_BASE_MODEL_PATH:-/kaggle/input/codet5_small}"
if [[ ! -d "$BASE_MODEL" ]]; then
  BASE_MODEL="${CODET5_SMALL_MODEL_PATH_FALLBACK:-Salesforce/codet5-small}"
fi

PRESERVED_200K_MODEL="${CODET5_PRESERVED_200K_MODEL_PATH:-$ROOT_DIR/work/codet5_small_ttt_airv_scaling_finish2_20260607_225457/model_ttt_200000}"
BASE_AIRV_ITEMS="${CODET5_BASE_AIRV_ANCHOR_ITEMS:-0,5000,10000}"
SAVED_AIRV_ITEMS="${CODET5_SAVED_200K_AIRV_ANCHOR_ITEMS:-0}"

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-1}"
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS="${ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS:-true}"
export TEST_MODE="${TEST_MODE:-1}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-100}"
export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-48}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export SE="${SE:-1}"
export GROUP_SIZE="${GROUP_SIZE:-}"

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

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
data_path=$DATA_PATH
base_model=$BASE_MODEL
preserved_200k_model=$PRESERVED_200K_MODEL
base_airv_anchor_items=$BASE_AIRV_ITEMS
saved_200k_airv_anchor_items=$SAVED_AIRV_ITEMS
loss=standard_ce
nextlat=false
sidecarrank=true
EOF

echo "base_model=$BASE_MODEL"
echo "preserved_200k_model=$PRESERVED_200K_MODEL"
echo "data_path=$DATA_PATH"
echo "base_airv_anchor_items=$BASE_AIRV_ITEMS"
echo "saved_200k_airv_anchor_items=$SAVED_AIRV_ITEMS"

run_decode_grid() {
  local label="$1"
  local model_path="$2"
  local inference_items="$3"
  local title="$4"
  local run_title="$5"
  local report_prefix="codet5_small_ttt_airv_missing_anchors_${STAMP}_${label}"
  local run_log="logs/${report_prefix}.phase.log"

  echo "[$(date -Is)] Starting phase: $label"
  echo "model_path=$model_path"
  echo "inference_items=$inference_items"
  echo "report_prefix=$report_prefix"
  echo "run_log=$run_log"

  export CODET5_SMALL_MODEL_PATH="$model_path"
  export RELOAD_PATH="$model_path"
  export PRESERVE_FINETUNED_MODEL="true"
  export CODET5_AIRV_DECODE_INFERENCE_ITEMS="$inference_items"
  export MODEL_CONFIG_MODULES="src.modules.config.model_configs.codet5_small_airv_decode_only"

  set +e
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "$report_prefix" \
    --title "$title" \
    --run-title "$run_title" \
    2>&1 | tee "$run_log"
  local status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished phase: $label status=$status"
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
}

run_decode_grid \
  "ttt0_airv_0_5k_10k" \
  "$BASE_MODEL" \
  "$BASE_AIRV_ITEMS" \
  "CodeT5 small base model missing AIRV anchors, 0/5000/10000 inference items" \
  "codet5_small_ttt0_airv_missing_anchors"

if [[ ! -f "$PRESERVED_200K_MODEL/config.json" ]]; then
  echo "[$(date -Is)] Missing preserved 200k TTT model: $PRESERVED_200K_MODEL" >&2
  exit 3
fi

run_decode_grid \
  "ttt200000_airv0" \
  "$PRESERVED_200K_MODEL" \
  "$SAVED_AIRV_ITEMS" \
  "CodeT5 small preserved 200000-TTT model, 0 AIRV inference items" \
  "codet5_small_saved_ttt200000_airv0"

echo "[$(date -Is)] Reports written:"
ls -1t "test_reports/codet5_small_ttt_airv_missing_anchors_${STAMP}"* 2>/dev/null || true
echo "[$(date -Is)] CodeT5-small missing TTT/AIRV anchor queue complete"
