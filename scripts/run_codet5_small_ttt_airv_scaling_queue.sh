#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${CODET5_TTT_AIRV_SCALING_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/work/codet5_small_ttt_airv_scaling_${STAMP}}"
WAIT_SESSION="${WAIT_SESSION:-}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi

mkdir -p logs "$RUN_ROOT"
MASTER_LOG="logs/codet5_small_ttt_airv_scaling_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] CodeT5-small TTT/AIRV scaling queue"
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
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-96}"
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

TTT_BUDGETS="${CODET5_TTT_AXIS_BUDGETS:-20000,50000,100000,200000}"
ANCHOR_INFERENCE_ITEMS="${CODET5_TTT_AXIS_INFERENCE_ITEMS:-30000}"
AIRV_SWEEP_TTT="${CODET5_AIRV_SWEEP_TTT:-200000}"
AIRV_SWEEP_ITEMS="${CODET5_AIRV_AXIS_INFERENCE_ITEMS:-5000,10000,30000,60000}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
data_path=$DATA_PATH
base_model=$BASE_MODEL
ttt_axis_budgets=$TTT_BUDGETS
ttt_axis_inference_items=$ANCHOR_INFERENCE_ITEMS
airv_sweep_ttt=$AIRV_SWEEP_TTT
airv_axis_inference_items=$AIRV_SWEEP_ITEMS
loss=standard_ce
nextlat=false
sidecarrank=true
EOF

echo "base_model=$BASE_MODEL"
echo "data_path=$DATA_PATH"
echo "ttt_axis_budgets=$TTT_BUDGETS"
echo "ttt_axis_inference_items=$ANCHOR_INFERENCE_ITEMS"
echo "airv_sweep_ttt=$AIRV_SWEEP_TTT"
echo "airv_axis_inference_items=$AIRV_SWEEP_ITEMS"

run_grid() {
  local label="$1"
  local module="$2"
  local title="$3"
  local run_title="$4"
  local report_prefix="codet5_small_ttt_airv_scaling_${STAMP}_${label}"
  local run_log="logs/${report_prefix}.phase.log"

  echo "[$(date -Is)] Starting phase: $label"
  echo "module=$module"
  echo "report_prefix=$report_prefix"
  echo "run_log=$run_log"
  export MODEL_CONFIG_MODULES="$module"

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

echo "[$(date -Is)] Phase 0: base-model AIRV-only anchor at ${ANCHOR_INFERENCE_ITEMS} inference items"
export CODET5_SMALL_MODEL_PATH="$BASE_MODEL"
export RELOAD_PATH="$RUN_ROOT/base_decode_only_no_ttt"
export PRESERVE_FINETUNED_MODEL="true"
export CODET5_AIRV_DECODE_INFERENCE_ITEMS="$ANCHOR_INFERENCE_ITEMS"
run_grid \
  "ttt0_airv${ANCHOR_INFERENCE_ITEMS}" \
  "src.modules.config.model_configs.codet5_small_airv_decode_only" \
  "CodeT5 small base-model AIRV-only hard100, ${ANCHOR_INFERENCE_ITEMS} inference items" \
  "codet5_small_ttt0_airv${ANCHOR_INFERENCE_ITEMS}"

IFS=',' read -r -a TTT_VALUES <<< "$TTT_BUDGETS"
SWEEP_MODEL=""
for raw_ttt in "${TTT_VALUES[@]}"; do
  ttt="$(echo "$raw_ttt" | tr -d '[:space:]')"
  [[ -z "$ttt" ]] && continue
  export CODET5_SMALL_MODEL_PATH="$BASE_MODEL"
  export RELOAD_PATH="$RUN_ROOT/model_ttt_${ttt}"
  export PRESERVE_FINETUNED_MODEL="true"
  export CODET5_AIRV_SCALING_TTT_ITEMS="$ttt"
  export CODET5_AIRV_SCALING_INFERENCE_ITEMS="$ANCHOR_INFERENCE_ITEMS"

  run_grid \
    "ttt${ttt}_airv${ANCHOR_INFERENCE_ITEMS}" \
    "src.modules.config.model_configs.codet5_small_airv_scaling_full100_grid" \
    "CodeT5 small CE SidecarRank-AIRV hard100, ${ttt} TTT, ${ANCHOR_INFERENCE_ITEMS} inference" \
    "codet5_small_ttt${ttt}_airv${ANCHOR_INFERENCE_ITEMS}"

  if [[ "$ttt" == "$AIRV_SWEEP_TTT" ]]; then
    SWEEP_MODEL="$RELOAD_PATH"
  fi
done

if [[ -z "$SWEEP_MODEL" ]]; then
  SWEEP_MODEL="$RUN_ROOT/model_ttt_${AIRV_SWEEP_TTT}"
fi
if [[ ! -f "$SWEEP_MODEL/config.json" ]]; then
  echo "[$(date -Is)] AIRV sweep checkpoint is missing or incomplete: $SWEEP_MODEL" >&2
  exit 3
fi

echo "[$(date -Is)] Phase 2: AIRV decode-only sweep from preserved ${AIRV_SWEEP_TTT}-TTT model"
export CODET5_SMALL_MODEL_PATH="$SWEEP_MODEL"
export RELOAD_PATH="$SWEEP_MODEL"
export PRESERVE_FINETUNED_MODEL="true"
export CODET5_AIRV_DECODE_INFERENCE_ITEMS="$AIRV_SWEEP_ITEMS"
run_grid \
  "ttt${AIRV_SWEEP_TTT}_airv_axis_decode_only" \
  "src.modules.config.model_configs.codet5_small_airv_decode_only" \
  "CodeT5 small preserved ${AIRV_SWEEP_TTT}-TTT model, AIRV inference sweep" \
  "codet5_small_saved_ttt${AIRV_SWEEP_TTT}_airv_axis"

echo "[$(date -Is)] Reports written:"
ls -1t "test_reports/codet5_small_ttt_airv_scaling_${STAMP}"* 2>/dev/null || true
echo "[$(date -Is)] CodeT5-small TTT/AIRV scaling queue complete"
