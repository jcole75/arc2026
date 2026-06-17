#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
BASE_STAMP="${BASE_STAMP:-20260614_t5gemma1b_colorrow15k_lr_smoke_task1}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
LR_LIST="${LR_LIST:-5e-5 2e-5 1e-5 5e-6}"

cd "$ROOT_DIR"

for lr in $LR_LIST; do
  lr_tag="${lr//./p}"
  lr_tag="${lr_tag//-/_}"
  stamp="${BASE_STAMP}_lr${lr_tag}"
  run_root="${RUN_BASE}/${stamp}"
  mkdir -p "$run_root"

  echo "===== T5Gemma2 color-row LR smoke: lr=${lr} stamp=${stamp} ====="
  (
    export STAMP="$stamp"
    export RUN_ROOT="$run_root"
    export TEST_MODE_NUM_TASKS=1
    export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
    export SE=1
    export T5GEMMA2_1B_LEARNING_RATE="$lr"
    export T5GEMMA2_1B_GRID_TTT_ITEMS="${T5GEMMA2_1B_GRID_TTT_ITEMS:-2396}"
    export T5GEMMA2_1B_GRID_INFERENCE_ITEMS="${T5GEMMA2_1B_GRID_INFERENCE_ITEMS:-133}"
    export T5GEMMA2_1B_TRAIN_BATCH_SIZE="${T5GEMMA2_1B_TRAIN_BATCH_SIZE:-4}"
    export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="${T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS:-2}"
    export T5GEMMA2_1B_EVAL_BATCH_SIZE="${T5GEMMA2_1B_EVAL_BATCH_SIZE:-20}"
    export T5GEMMA2_1B_MAX_INPUT_LENGTH="${T5GEMMA2_1B_MAX_INPUT_LENGTH:-1200}"
    export T5GEMMA2_1B_LEFT_TRUNCATION="${T5GEMMA2_1B_LEFT_TRUNCATION:-true}"
    bash "$ROOT_DIR/scripts/run_t5gemma2_colorrow15k_ttt_airv_eval_20260614.sh"
  )
done
