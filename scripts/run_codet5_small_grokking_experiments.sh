#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source .venv/bin/activate

RUN_STAMP="${1:-$(date +%Y%m%d_%H%M%S)}"
SPLIT="${2:-hard10}"
HARD10_TASK_IDS="${HARD10_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"
HARD11_TASK_IDS="${HARD11_TASK_IDS:-task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49}"

case "$SPLIT" in
  hard10)
    TASK_IDS="$HARD10_TASK_IDS"
    TASK_COUNT=10
    ;;
  hard11)
    TASK_IDS="$HARD11_TASK_IDS"
    TASK_COUNT=11
    ;;
  *)
    echo "Unsupported split '$SPLIT' (expected hard10 or hard11)" >&2
    exit 2
    ;;
esac

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
export MODEL_CONFIG_MODULES=codet5_small_grokking_grid
export TEST_MODE=true
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true
export TEST_MODE_TASK_IDS="$TASK_IDS"
export TEST_MODE_NUM_TASKS="$TASK_COUNT"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export DATA_PATH="${DATA_PATH:-$ROOT/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="${ARC_DATA_PATH:-$DATA_PATH}"
export TOTAL_TIME_MINUTES="${TOTAL_TIME_MINUTES:-240}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-10}"
export GLOBAL_TTT_ENABLED=true
export GROUP_SIZE="${GROUP_SIZE:-1}"
export SE=1
export CODET5_PROMPT_FORMAT=legacy
export CODET5_GENERATION_MODE=standard
export CODET5_USE_NOTEBOOK_RUNNER=false
export CODET5_SELF_TTT_ENABLED=false
export CODET5_SYMBOLIC_FILTERS_ENABLED=false
export CODET5_SYMBOLIC_FILTERS_FALLBACK_ENABLED=false
export CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false
export CODET5_EVAL_BATCH_SIZE="${CODET5_EVAL_BATCH_SIZE:-64}"
export CODET5_PREVIEW_INTERVAL_BATCHES="${CODET5_PREVIEW_INTERVAL_BATCHES:-25}"
export CODET5_PREVIEW_MAX_SAMPLES="${CODET5_PREVIEW_MAX_SAMPLES:-1}"
export CODET5_SMALL_MODEL_PATH="${CODET5_SMALL_MODEL_PATH:-/kaggle/input/codet5_small}"
export CODET5_GROKKING_TTT_ITEMS="${CODET5_GROKKING_TTT_ITEMS:-320,960,2880}"
export CODET5_GROKKING_EPOCHS="${CODET5_GROKKING_EPOCHS:-1,4,12}"
export CODET5_GROKKING_INFERENCE_ITEMS="${CODET5_GROKKING_INFERENCE_ITEMS:-1000}"

echo "run_stamp=${RUN_STAMP}"
echo "split=${SPLIT}"
echo "task_ids=${TASK_IDS}"
echo "ttt_items=${CODET5_GROKKING_TTT_ITEMS} epochs=${CODET5_GROKKING_EPOCHS} inference_items=${CODET5_GROKKING_INFERENCE_ITEMS}"

read -r -a EXTRA_GRID_ARGS <<< "${IMPLICIT_GRID_EXTRA_ARGS:-}"

python -m src.main_implicit_grid_search \
  --report-prefix "codet5_small_${SPLIT}_grokking_${RUN_STAMP}" \
  --title "CodeT5 small ${SPLIT} TTT item count x epoch grokking grid" \
  --run-title "codet5_small_${SPLIT}_grokking_combo{combo_id}" \
  "${EXTRA_GRID_ARGS[@]}"
