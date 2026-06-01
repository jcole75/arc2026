#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${GIOTTO_CODET5_GOOD_BASELINE_STAMP:-$(date +%Y%m%d_%H%M%S)}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi
mkdir -p logs

QUEUE_LOG="logs/giotto_codet5_giotto_good_baseline_${STAMP}.log"
exec > >(tee -a "$QUEUE_LOG") 2>&1

echo "[$(date -Is)] Good-baseline Giotto/CodeT5-Giotto rerun started"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "queue_log=$QUEUE_LOG"

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export DATA_PATH="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
export ARC_DATA_PATH="$DATA_PATH"
export TEST_MODE="1"
export TEST_MODE_NUM_TASKS="100"
export TEST_MODE_SAMPLE_SEED="42"
export TEST_MODE_TASK_IDS=""
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

export GIOTTO_LONGT5_MODEL_PATH="/media/jcole75/Acer/arc2026-models/giotto/arc-model"
export CODET5_SMALL_MODEL_PATH="/kaggle/input/codet5_small"
export CODET5_LARGE_MODEL_PATH="/kaggle/input/codet5-large"

# Restore the hard100 settings that produced the previous 60-64/100 Giotto runs.
export GIOTTO_ADAPTIVE_ENABLED="false"
export GIOTTO_CANDIDATE_POOL_TOP_K="${GIOTTO_CANDIDATE_POOL_TOP_K:-16}"
export GIOTTO_DEADLINE_GUARD_SECONDS="${GIOTTO_DEADLINE_GUARD_SECONDS:-120}"
export GIOTTO_DISABLE_TASK_SHARDING="true"
export GIOTTO_EVAL_BATCH_SIZE="${GIOTTO_EVAL_BATCH_SIZE:-2}"
export GIOTTO_FILTERING_FALLBACK_ENABLED="true"
export GIOTTO_FORCE_SINGLE_WORKER="true"
export GIOTTO_GENERATION_BEAM_SIZE="3"
export GIOTTO_GENERATION_NUM_VIEWS="4"
export GIOTTO_GENERATION_TRAVERSAL="row_by_row"
export GIOTTO_GRADIENT_ACCUMULATION_STEPS="1"
export GIOTTO_GROUP_ALL_TASKS="false"
export GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS="1"
export GIOTTO_MAX_SUPPORT_PAIRS="1"
export GIOTTO_NUM_PROCS="0"
export GIOTTO_RETURN_TOP_K="2"
export GIOTTO_SCORING_CANDIDATE_LIMIT="4"
export GIOTTO_SCORING_TRAVERSALS="row_by_row"
export GIOTTO_SCORING_USE_D4="true"
export GIOTTO_SUBPROCESS_RESERVE_SECONDS="${GIOTTO_SUBPROCESS_RESERVE_SECONDS:-60}"
export GIOTTO_TRAIN_EPOCHS="2"
export GIOTTO_TTT_COLOR_PERMUTATIONS="2"
export GIOTTO_TTT_DEMO_REORDERS="2"
export GIOTTO_TTT_MAX_ITEMS="0"
export GIOTTO_TTT_MAX_SUPPORT_PAIRS="1"
export GIOTTO_TTT_TRAVERSALS="row_by_row"
export GIOTTO_TTT_USE_ALL_D4="true"
export GIOTTO_USE_BF16="true"
export GIOTTO_USE_FP16="false"
export GIOTTO_USE_GRADIENT_CHECKPOINTING="true"

# Apply the same Giotto task/view/scoring profile to the CodeT5 wrappers.
export CODET5_GIOTTO_MAX_INPUT_LENGTH="4096"
export CODET5_GIOTTO_MAX_TARGET_LENGTH="1000"
export CODET5_GIOTTO_MAX_GENERATION_LENGTH="1000"
export CODET5_GIOTTO_TRAIN_EPOCHS="2"
export CODET5_GIOTTO_GRADIENT_ACCUMULATION_STEPS="1"
export CODET5_GIOTTO_USE_GRADIENT_CHECKPOINTING="true"
export CODET5_GIOTTO_USE_BF16="true"
export CODET5_GIOTTO_USE_FP16="false"
export CODET5_GIOTTO_USE_MIXED_PRECISION_INFERENCE="true"
export CODET5_GIOTTO_GENERATION_NUM_VIEWS="4"
export CODET5_GIOTTO_GENERATION_BEAM_SIZE="3"
export CODET5_GIOTTO_RETURN_TOP_K="2"
export CODET5_GIOTTO_CANDIDATE_POOL_TOP_K="$GIOTTO_CANDIDATE_POOL_TOP_K"
export CODET5_GIOTTO_SCORING_CANDIDATE_LIMIT="4"
export CODET5_GIOTTO_SCORING_TRAVERSALS="row_by_row"
export CODET5_GIOTTO_SCORING_USE_D4="true"
export CODET5_GIOTTO_TTT_COLOR_PERMUTATIONS="2"
export CODET5_GIOTTO_TTT_DEMO_REORDERS="2"
export CODET5_GIOTTO_TTT_MAX_ITEMS="0"
export CODET5_GIOTTO_TTT_USE_ALL_D4="true"
export CODET5_GIOTTO_MAX_SUPPORT_PAIRS="1"
export CODET5_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS="1"
export CODET5_GIOTTO_TTT_MAX_SUPPORT_PAIRS="1"
export CODET5_GIOTTO_FORCE_SINGLE_WORKER="true"
export CODET5_GIOTTO_DISABLE_TASK_SHARDING="true"
export CODET5_GIOTTO_NUM_PROCS="0"
export CODET5_GIOTTO_DEDUPLICATE_TTT_KEYS="true"

run_one() {
  local label="$1"
  local module="$2"
  local title="$3"
  local run_title="$4"
  local report_prefix="${label}_${STAMP}"
  local run_log="logs/${report_prefix}.log"

  echo "[$(date -Is)] Starting ${label}: module=${module}"
  echo "[$(date -Is)] Run log: ${run_log}"
  export MODEL_CONFIG_MODULES="src.modules.config.model_configs.${module}"

  set +e
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "$report_prefix" \
    --title "$title" \
    --run-title "$run_title" \
    2>&1 | tee "$run_log"
  local status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished ${label} with status ${status}"
  return 0
}

run_one \
  "giotto_goodbaseline_hard100" \
  "giotto_longt5_fullft_best_support1" \
  "Giotto good-baseline hard100 support1 v4 b3 c2 r2 ep2" \
  "giotto_goodbaseline_hard100_support1_v4_b3_c2_r2_ep2"

run_one \
  "codet5_small_giotto_goodbaseline_hard100" \
  "codet5_small_giotto" \
  "CodeT5 small Giotto good-baseline hard100 support1 v4 b3 c2 r2 ep2" \
  "codet5_small_giotto_goodbaseline_hard100_support1_v4_b3_c2_r2_ep2"

run_one \
  "codet5_large_giotto_goodbaseline_hard100" \
  "codet5_large_giotto" \
  "CodeT5 large Giotto good-baseline hard100 support1 v4 b3 c2 r2 ep2" \
  "codet5_large_giotto_goodbaseline_hard100_support1_v4_b3_c2_r2_ep2"

echo "[$(date -Is)] Good-baseline Giotto/CodeT5-Giotto rerun queue complete"
