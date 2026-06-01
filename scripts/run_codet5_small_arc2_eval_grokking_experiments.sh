#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source .venv/bin/activate

RUN_STAMP="${1:-$(date +%Y%m%d_%H%M%S)}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
export MODEL_CONFIG_MODULES=codet5_small_grokking_grid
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
export CODET5_EVAL_BATCH_SIZE="${CODET5_EVAL_BATCH_SIZE:-64}"
export CODET5_PREVIEW_INTERVAL_BATCHES="${CODET5_PREVIEW_INTERVAL_BATCHES:-25}"
export CODET5_PREVIEW_MAX_SAMPLES="${CODET5_PREVIEW_MAX_SAMPLES:-1}"
export CODET5_SMALL_MODEL_PATH="${CODET5_SMALL_MODEL_PATH:-/kaggle/input/codet5_small}"

# Fixed-work grokking grid: more augmentation variety vs. more repeated epochs.
export CODET5_GROKKING_ZIP_GRID=true
export CODET5_GROKKING_TTT_ITEMS="${CODET5_GROKKING_TTT_ITEMS:-70000,23333,7000}"
export CODET5_GROKKING_EPOCHS="${CODET5_GROKKING_EPOCHS:-1,3,10}"
export CODET5_GROKKING_INFERENCE_ITEMS="${CODET5_GROKKING_INFERENCE_ITEMS:-20000}"

echo "run_stamp=${RUN_STAMP}"
echo "data_path=${DATA_PATH}"
echo "test_mode=${TEST_MODE}"
echo "group_size=${GROUP_SIZE}"
echo "ttt_items=${CODET5_GROKKING_TTT_ITEMS} epochs=${CODET5_GROKKING_EPOCHS} inference_items=${CODET5_GROKKING_INFERENCE_ITEMS}"

read -r -a EXTRA_GRID_ARGS <<< "${IMPLICIT_GRID_EXTRA_ARGS:-}"

python -m src.main_implicit_grid_search \
  --report-prefix "codet5_small_arc2_eval_grokking_${RUN_STAMP}" \
  --title "CodeT5 small ARC-AGI-2 eval TTT item count x epoch grokking grid" \
  --run-title "codet5_small_arc2_eval_grokking_combo{combo_id}" \
  "${EXTRA_GRID_ARGS[@]}"
