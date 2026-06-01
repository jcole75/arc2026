#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source .venv/bin/activate

RUN_STAMP="${1:-$(date +%Y%m%d_%H%M%S)}"
DEFAULT_LARGE_MODEL="/kaggle/input/codet5-large"
if [[ ! -d "$DEFAULT_LARGE_MODEL" ]]; then
  DEFAULT_LARGE_MODEL="/home/jcole75/.cache/huggingface/hub/models--Salesforce--codet5-large/snapshots/4ca0fb4dc19d81c35a7dffe4356d8a6236a687b4"
fi
if [[ ! -d "$DEFAULT_LARGE_MODEL" ]]; then
  DEFAULT_LARGE_MODEL="Salesforce/codet5-large"
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
export MODEL_CONFIG_MODULES=codet5_large_grokking_grid
export TEST_MODE=false
export DATA_PATH="${DATA_PATH:-$ROOT/data/arc-agi-2_evaluation_challenges.json}"
export ARC_DATA_PATH="${ARC_DATA_PATH:-$DATA_PATH}"
export TOTAL_TIME_MINUTES="${TOTAL_TIME_MINUTES:-1440}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-10}"
export GLOBAL_TTT_ENABLED=true
export GROUP_SIZE="${GROUP_SIZE:-200}"
export SE=1
export CODET5_PROMPT_FORMAT=legacy
export CODET5_GENERATION_MODE=standard
export CODET5_USE_NOTEBOOK_RUNNER=false
export CODET5_SELF_TTT_ENABLED=false
export CODET5_SYMBOLIC_FILTERS_ENABLED=false
export CODET5_SYMBOLIC_FILTERS_FALLBACK_ENABLED=false
export CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false
export CODET5_USE_BF16_TRAINING="${CODET5_USE_BF16_TRAINING:-true}"
export CODET5_USE_FP16_TRAINING="${CODET5_USE_FP16_TRAINING:-false}"
export CODET5_USE_MIXED_PRECISION_INFERENCE="${CODET5_USE_MIXED_PRECISION_INFERENCE:-true}"
export CODET5_EVAL_BATCH_SIZE="${CODET5_EVAL_BATCH_SIZE:-8}"
export CODET5_PREVIEW_INTERVAL_BATCHES="${CODET5_PREVIEW_INTERVAL_BATCHES:-25}"
export CODET5_PREVIEW_MAX_SAMPLES="${CODET5_PREVIEW_MAX_SAMPLES:-1}"
export CODET5_LARGE_MODEL_PATH="${CODET5_LARGE_MODEL_PATH:-$DEFAULT_LARGE_MODEL}"

# Fixed-work grokking grid for CodeT5-large. These are intentionally lighter
# than the CodeT5-small grid because large-model AIRV cost dominated prior runs.
export CODET5_GROKKING_ZIP_GRID=true
export CODET5_GROKKING_TTT_ITEMS="${CODET5_GROKKING_TTT_ITEMS:-20000,6667,2000}"
export CODET5_GROKKING_EPOCHS="${CODET5_GROKKING_EPOCHS:-1,3,10}"
export CODET5_GROKKING_INFERENCE_ITEMS="${CODET5_GROKKING_INFERENCE_ITEMS:-5000}"

echo "run_stamp=${RUN_STAMP}"
echo "model_path=${CODET5_LARGE_MODEL_PATH}"
echo "data_path=${DATA_PATH}"
echo "test_mode=${TEST_MODE}"
echo "group_size=${GROUP_SIZE}"
echo "ttt_items=${CODET5_GROKKING_TTT_ITEMS} epochs=${CODET5_GROKKING_EPOCHS} inference_items=${CODET5_GROKKING_INFERENCE_ITEMS}"
echo "eval_batch_size=${CODET5_EVAL_BATCH_SIZE}"

read -r -a EXTRA_GRID_ARGS <<< "${IMPLICIT_GRID_EXTRA_ARGS:-}"

python -m src.main_implicit_grid_search \
  --report-prefix "codet5_large_arc2_eval_grokking_${RUN_STAMP}" \
  --title "CodeT5 large ARC-AGI-2 eval TTT item count x epoch grokking grid" \
  --run-title "codet5_large_arc2_eval_grokking_combo{combo_id}" \
  "${EXTRA_GRID_ARGS[@]}"
