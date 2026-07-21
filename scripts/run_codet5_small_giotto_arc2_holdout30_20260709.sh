#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${CODET5_SMALL_GIOTTO_ARC2_STAMP:-$(date +%Y%m%d_%H%M%S)}"
HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
DATA_PATH="${DATA_PATH:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
SOLUTIONS_PATH="${SOLUTIONS_PATH:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
HOLD_FILE="${EVAL_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
HOLD_TOKEN="codet5_small_giotto_arc2:${STAMP}:$$"
REPORT_PREFIX="codet5_small_giotto_arc2_holdout30_goodbaseline_${STAMP}"
RUN_TITLE="codet5_small_giotto_arc2_holdout30_support1_v4_b3_c2_r2_ep2"
LOG_PATH="$ROOT_DIR/logs/${REPORT_PREFIX}.log"

cleanup() {
  if [[ -f "$HOLD_FILE" ]] && grep -Fqx "token=$HOLD_TOKEN" "$HOLD_FILE"; then
    rm -f "$HOLD_FILE"
  fi
}
trap cleanup EXIT INT TERM

cd "$ROOT_DIR"
mkdir -p "$ROOT_DIR/logs" "$(dirname "$HOLD_FILE")"
cat > "$HOLD_FILE" <<EOF
Held for CodeT5-small Giotto ARC2 holdout30 evaluation.
token=$HOLD_TOKEN
created=$(date -Is)
EOF

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DATA_PATH="$DATA_PATH"
export DATA_PATH
export SOLUTIONS_PATH
export MODEL_CONFIG_MODULES="src.modules.config.model_configs.codet5_small_giotto"
export CODET5_SMALL_MODEL_PATH="${CODET5_SMALL_MODEL_PATH:-/kaggle/input/codet5_small}"

export TEST_MODE="1"
export DETECT_TEST_MODE_ID="false"
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS="true"
export TEST_MODE_NUM_TASKS="30"
export TEST_MODE_SAMPLE_SEED="42"
export TEST_MODE_TASK_IDS=""
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-12}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-10}"

# Matched CodeT5 Giotto good-baseline profile from the hard100 runs.
export GIOTTO_ADAPTIVE_ENABLED="false"
export GIOTTO_CANDIDATE_POOL_TOP_K="16"
export GIOTTO_DEADLINE_GUARD_SECONDS="120"
export GIOTTO_DISABLE_TASK_SHARDING="true"
export GIOTTO_EVAL_BATCH_SIZE="2"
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
export GIOTTO_SUBPROCESS_RESERVE_SECONDS="60"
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
export CODET5_GIOTTO_CANDIDATE_POOL_TOP_K="16"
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

echo "[$(date -Is)] Starting CodeT5-small Giotto ARC2 holdout30"
echo "model=$CODET5_SMALL_MODEL_PATH"
echo "data=$DATA_PATH"
echo "solutions=$SOLUTIONS_PATH"
echo "profile=views4 beam3 colors2 reorders2 epochs2 support1 d4score"
echo "report_prefix=$REPORT_PREFIX"
echo "log=$LOG_PATH"

"$PYTHON_BIN" -m src.main_implicit_grid_search \
  --report-prefix "$REPORT_PREFIX" \
  --title "CodeT5-small Giotto ARC2 holdout30 support1 v4 b3 c2 r2 ep2" \
  --run-title "$RUN_TITLE" \
  2>&1 | tee "$LOG_PATH"
