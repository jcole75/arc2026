#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
cd "$ROOT_DIR"

run_condition() {
  local stamp="$1"
  local mode="$2"
  local batch="$3"
  local ttt_items="$4"
  local inf_items="$5"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] support follow-up: stamp=$stamp mode=$mode batch=$batch ttt=$ttt_items inf=$inf_items"
  echo "======================================================================"

  RUN_ROOT="$RUN_BASE/$stamp" \
  T5GEMMA2_1B_SUPPORT_STAMP="$stamp" \
  T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_TRAIN_BATCH_SIZE="$batch" \
  T5GEMMA2_1B_GROUP_TTT_BATCHES=true \
  TEST_MODE_NUM_TASKS=10 \
  TEST_MODE_SAMPLE_SEED=42 \
  T5GEMMA2_1B_GRID_TTT_ITEMS="$ttt_items" \
  T5GEMMA2_1B_GRID_INFERENCE_ITEMS="$inf_items" \
  scripts/run_t5gemma2_1b_support_reduction_real1color.sh
}

run_condition "20260613_support1_half_10task" "support1_half" 2 500 50
run_condition "20260613_real1_color_row_bs3_10task" "real1_color_row" 3 500 50
run_condition "20260613_real2_color_row_repeat_10task" "real2_color_row" 2 500 50
run_condition "20260613_color_row_repeat_10task" "color_row" 2 500 50
run_condition "20260613_color_row_airv100_10task" "color_row" 2 500 100
