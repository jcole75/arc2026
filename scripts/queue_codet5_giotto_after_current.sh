#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
WAIT_PID="${WAIT_PID:-788197}"
WAIT_MATCH="${WAIT_MATCH:-giotto_hard100_submission_like_20260530_205504}"
WAIT_INTERVAL_SECONDS="${WAIT_INTERVAL_SECONDS:-60}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${CODET5_GIOTTO_QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi
mkdir -p logs

QUEUE_LOG="logs/codet5_giotto_queue_${STAMP}.log"
exec > >(tee -a "$QUEUE_LOG") 2>&1

echo "[$(date -Is)] Queue started"
echo "root=$ROOT_DIR"
echo "wait_pid=$WAIT_PID"
echo "wait_match=$WAIT_MATCH"
echo "queue_log=$QUEUE_LOG"

while [[ -d "/proc/$WAIT_PID" ]]; do
  cmdline="$(tr '\0' ' ' < "/proc/$WAIT_PID/cmdline" 2>/dev/null || true)"
  if [[ -z "$cmdline" || "$cmdline" != *"$WAIT_MATCH"* ]]; then
    echo "[$(date -Is)] Wait PID no longer matches target command; continuing."
    break
  fi
  echo "[$(date -Is)] Waiting for PID $WAIT_PID..."
  sleep "$WAIT_INTERVAL_SECONDS"
done

echo "[$(date -Is)] Upstream Giotto run finished or no longer matches; launching CodeT5 Giotto runs."

export DATA_PATH="/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
export TEST_MODE="1"
export TEST_MODE_NUM_TASKS="100"
export TEST_MODE_SAMPLE_SEED="42"
export TEST_MODE_TASK_IDS=""
export TOTAL_TIME_HOURS="72"

export CODET5_SMALL_MODEL_PATH="/kaggle/input/codet5_small"
export CODET5_LARGE_MODEL_PATH="/kaggle/input/codet5-large"

export GIOTTO_ADAPTIVE_ENABLED="false"
export GIOTTO_CANDIDATE_POOL_TOP_K="16"
export GIOTTO_DEADLINE_GUARD_SECONDS="120"
export GIOTTO_DISABLE_TASK_SHARDING="true"
export GIOTTO_EVAL_BATCH_SIZE="1"
export GIOTTO_FILTERING_FALLBACK_ENABLED="true"
export GIOTTO_FORCE_SINGLE_WORKER="true"
export GIOTTO_GENERATION_BEAM_SIZE="5"
export GIOTTO_GENERATION_NUM_VIEWS="16"
export GIOTTO_GENERATION_TRAVERSAL="row_by_row"
export GIOTTO_GRADIENT_ACCUMULATION_STEPS="1"
export GIOTTO_GROUP_ALL_TASKS="false"
export GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS="1"
export GIOTTO_MAX_SUPPORT_PAIRS="1"
export GIOTTO_NUM_PROCS="0"
export GIOTTO_RETURN_TOP_K="2"
export GIOTTO_SCORING_CANDIDATE_LIMIT="16"
export GIOTTO_SCORING_TRAVERSALS="row_by_row"
export GIOTTO_SCORING_USE_D4="false"
export GIOTTO_SUBPROCESS_RESERVE_SECONDS="60"
export GIOTTO_TRAIN_BATCH_SIZE="2"
export GIOTTO_TRAIN_EPOCHS="1"
export GIOTTO_TTT_COLOR_PERMUTATIONS="3"
export GIOTTO_TTT_DEMO_REORDERS="3"
export GIOTTO_TTT_MAX_ITEMS="12"
export GIOTTO_TTT_MAX_SUPPORT_PAIRS="1"
export GIOTTO_TTT_TRAVERSALS="row_by_row"
export GIOTTO_TTT_USE_ALL_D4="true"
export GIOTTO_USE_BF16="true"
export GIOTTO_USE_FP16="false"
export GIOTTO_USE_GRADIENT_CHECKPOINTING="true"

export CODET5_GIOTTO_MAX_INPUT_LENGTH="10000"
export CODET5_GIOTTO_MAX_TARGET_LENGTH="1000"
export CODET5_GIOTTO_MAX_GENERATION_LENGTH="1000"
export CODET5_GIOTTO_USE_MIXED_PRECISION_INFERENCE="true"

run_one() {
  local label="$1"
  local module="$2"
  local report_prefix="codet5_${label}_giotto_hard100_submission_like_${STAMP}"
  local run_log="logs/${report_prefix}.log"

  echo "[$(date -Is)] Starting ${label}: module=${module}"
  echo "[$(date -Is)] Run log: ${run_log}"
  export MODEL_CONFIG_MODULES="src.modules.config.model_configs.${module}"

  set +e
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "$report_prefix" \
    --title "CodeT5 ${label} Giotto hard100 v16 b5 c3 r3 ep1" \
    --run-title "codet5_${label}_giotto_hard100_v16_b5_c3_r3_ep1" \
    2>&1 | tee "$run_log"
  local status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished ${label} with status ${status}"
  return 0
}

run_one "small" "codet5_small_giotto"
run_one "large" "codet5_large_giotto"

echo "[$(date -Is)] CodeT5 Giotto queue complete"
