#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
cd "$ROOT_DIR"

mkdir -p "$RUN_BASE"
QUEUE_LOG="$RUN_BASE/20260613_flopsmatch8192_allitems_after_current_queue.log"
exec > >(tee -a "$QUEUE_LOG") 2>&1

MATCH_REFERENCE="per-group flopsmatch sweep, same total TTT/AIRV item counts"
MATCH_PROXY="same total generated item budgets; task_group_size=0"
INFERENCE_BATCHING="dynamic_token_packed"
MAX_TOKENS_PER_BATCH="${T5GEMMA2_1B_MAX_TOKENS_PER_BATCH:-120000}"
DYNAMIC_MAX_BATCH_SIZE="${T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE:-128}"
FALLBACK_EVAL_BATCH_SIZE="${T5GEMMA2_1B_EVAL_BATCH_SIZE:-20}"

write_allitems_note() {
  local run_root="$1"
  local stamp="$2"
  local mode="$3"
  local batch="$4"
  local grad_acc="$5"
  local per_group_ttt="$6"
  local per_group_inf="$7"
  local total_ttt="$8"
  local total_inf="$9"

  mkdir -p "$run_root"
  cat > "$run_root/allitems_match_plan.txt" <<EOF
stamp=$stamp
reference=$MATCH_REFERENCE
match_proxy=$MATCH_PROXY
support_pair_mode=$mode
train_batch_size=$batch
gradient_accumulation_steps=$grad_acc
task_group_size=0
inference_batching=$INFERENCE_BATCHING
max_tokens_per_batch=$MAX_TOKENS_PER_BATCH
dynamic_max_batch_size=$DYNAMIC_MAX_BATCH_SIZE
fallback_eval_batch_size=$FALLBACK_EVAL_BATCH_SIZE
per_group_sweep_ttt_items=$per_group_ttt
per_group_sweep_inference_items=$per_group_inf
total_ttt_items=$total_ttt
total_inference_items=$total_inf
max_input_length=8192
max_target_length=1024
max_generation_length=1024
left_truncation=true
match_ttt_augmentations=true
match_ttt_augmentations_fallback=none
notes=Follow-up to the per-parent-group FLOP-matched support sweep. This run trains and infers over all 10 active items together by setting task_group_size=0, while keeping the same total TTT and AIRV item budgets that the corresponding grouped sweep used across all ten one-item groups.
EOF
}

run_condition() {
  local stamp="$1"
  local mode="$2"
  local batch="$3"
  local grad_acc="$4"
  local per_group_ttt="$5"
  local per_group_inf="$6"
  local adjacent="$7"

  local total_ttt=$((per_group_ttt * 10))
  local total_inf=$((per_group_inf * 10))
  local run_root="$RUN_BASE/$stamp"
  write_allitems_note "$run_root" "$stamp" "$mode" "$batch" "$grad_acc" "$per_group_ttt" "$per_group_inf" "$total_ttt" "$total_inf"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] all-items support run: stamp=$stamp mode=$mode batch=$batch grad_acc=$grad_acc task_group_size=0 dynamic_batch_tokens=$MAX_TOKENS_PER_BATCH dynamic_max_batch=$DYNAMIC_MAX_BATCH_SIZE total_ttt=$total_ttt total_inf=$total_inf adjacent=$adjacent"
  echo "======================================================================"

  RUN_ROOT="$run_root" \
  ARC_DISABLE_TQDM=0 \
  T5GEMMA2_1B_SUPPORT_STAMP="$stamp" \
  T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_TRAIN_BATCH_SIZE="$batch" \
  T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$grad_acc" \
  T5GEMMA2_1B_TASK_GROUP_SIZE=0 \
  T5GEMMA2_1B_EVAL_BATCH_SIZE="$FALLBACK_EVAL_BATCH_SIZE" \
  T5GEMMA2_1B_USE_DYNAMIC_BATCHING=true \
  T5GEMMA2_1B_MAX_TOKENS_PER_BATCH="$MAX_TOKENS_PER_BATCH" \
  T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE="$DYNAMIC_MAX_BATCH_SIZE" \
  T5GEMMA2_1B_GROUP_TTT_BATCHES=true \
  T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT="$adjacent" \
  TEST_MODE_NUM_TASKS=10 \
  TEST_MODE_SAMPLE_SEED=42 \
  T5GEMMA2_1B_GRID_TTT_ITEMS="$total_ttt" \
  T5GEMMA2_1B_GRID_INFERENCE_ITEMS="$total_inf" \
  T5GEMMA2_1B_MAX_INPUT_LENGTH=8192 \
  T5GEMMA2_1B_MAX_TARGET_LENGTH=1024 \
  T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024 \
  T5GEMMA2_1B_LEFT_TRUNCATION=true \
  T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true \
  T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none \
  PRESERVE_FINETUNED_MODEL=false \
  scripts/run_t5gemma2_1b_support_reduction_real1color.sh
}

echo "[$(date -Is)] Starting all-items follow-up queue"
echo "queue_log=$QUEUE_LOG"

run_condition "20260613_flopsmatch8192_allitems_fullsupport_8192_original_10task" "original" 1 2 500 50 false
run_condition "20260613_flopsmatch8192_allitems_support1_random_half_bs2ga2_10task" "support1_random_half" 2 2 1798 54 true
run_condition "20260613_flopsmatch8192_allitems_mixed_color_row_bs2ga2_10task" "mixed_color_row" 2 2 1495 40 true
run_condition "20260613_flopsmatch8192_allitems_real1_color_row_bs2ga2_10task" "real1_color_row" 2 2 1069 24 false

echo "[$(date -Is)] All-items follow-up queue complete"
