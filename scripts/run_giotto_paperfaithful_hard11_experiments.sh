#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source .venv/bin/activate

RUN_STAMP="${1:-$(date +%Y%m%d_%H%M%S)}"
HARD11_TASK_IDS="${HARD11_TASK_IDS:-task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
export TEST_MODE=1
export TEST_MODE_TASK_IDS="${HARD11_TASK_IDS}"
export TEST_MODE_NUM_TASKS=11
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export DATA_PATH="${DATA_PATH:-$ROOT/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="${ARC_DATA_PATH:-$DATA_PATH}"
export MODEL_PATHS="${MODEL_PATHS:-/media/jcole75/Acer/arc2026-models/giotto/arc-model}"
export GIOTTO_LONGT5_MODEL_PATH="${GIOTTO_LONGT5_MODEL_PATH:-$MODEL_PATHS}"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export GIOTTO_DEADLINE_GUARD_SECONDS="${GIOTTO_DEADLINE_GUARD_SECONDS:-120}"
export GIOTTO_SUBPROCESS_RESERVE_SECONDS="${GIOTTO_SUBPROCESS_RESERVE_SECONDS:-60}"
export GIOTTO_USE_BF16=true
export GIOTTO_USE_FP16=false
export GIOTTO_USE_GRADIENT_CHECKPOINTING=true
export GIOTTO_TRAIN_BATCH_SIZE=2
export GIOTTO_GRADIENT_ACCUMULATION_STEPS=1
export GIOTTO_EVAL_BATCH_SIZE=1
export GIOTTO_FILTERING_FALLBACK_ENABLED=true
export GIOTTO_ADAPTIVE_ENABLED=false

echo "run_stamp=${RUN_STAMP}"
echo "hard11_task_ids=${HARD11_TASK_IDS}"
echo "model=${GIOTTO_LONGT5_MODEL_PATH}"

MODEL_CONFIG_MODULES=giotto_longt5_paperfaithful_hard11_grid \
python -m src.main_implicit_grid_search \
  --report-prefix "giotto_hard11_paperfaithful_${RUN_STAMP}" \
  --title "Giotto hard11 paper-faithful TTT variety x epoch grid" \
  --run-title "giotto_hard11_paperfaithful_combo{combo_id}"
