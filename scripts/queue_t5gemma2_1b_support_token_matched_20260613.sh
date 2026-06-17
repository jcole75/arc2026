#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
cd "$ROOT_DIR"

# Token-matched against the clean full-support 8192-context 10-task baseline:
#   original support, TTT=500, AIRV=50, seed=42
# Counts were computed with the actual T5Gemma numericchars tokenizer and
# max_input=8192/max_target=1024 on the same sampled ARC 1.5 tasks.
MATCH_REFERENCE="original_8192_ttt500_airv50_seed42"

write_match_note() {
  local run_root="$1"
  local stamp="$2"
  local mode="$3"
  local batch="$4"
  local grad_acc="$5"
  local ttt_items="$6"
  local inf_items="$7"

  mkdir -p "$run_root"
  cat > "$run_root/token_match_plan.txt" <<EOF
stamp=$stamp
reference=$MATCH_REFERENCE
support_pair_mode=$mode
train_batch_size=$batch
gradient_accumulation_steps=$grad_acc
ttt_items=$ttt_items
inference_items=$inf_items
max_input_length=8192
max_target_length=1024
max_generation_length=1024
left_truncation=true
match_ttt_augmentations=true
match_ttt_augmentations_fallback=none
notes=Token-matched support-reduction run. Counts match the clean full-support 8192 baseline by average tokenizer-token budget, not by raw item count or wall clock.
EOF
}

run_condition() {
  local stamp="$1"
  local mode="$2"
  local batch="$3"
  local grad_acc="$4"
  local ttt_items="$5"
  local inf_items="$6"
  local adjacent="$7"

  local run_root="$RUN_BASE/$stamp"
  write_match_note "$run_root" "$stamp" "$mode" "$batch" "$grad_acc" "$ttt_items" "$inf_items"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] token-matched support run: stamp=$stamp mode=$mode batch=$batch grad_acc=$grad_acc ttt=$ttt_items inf=$inf_items adjacent=$adjacent"
  echo "======================================================================"

  RUN_ROOT="$run_root" \
  T5GEMMA2_1B_SUPPORT_STAMP="$stamp" \
  T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_TRAIN_BATCH_SIZE="$batch" \
  T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$grad_acc" \
  T5GEMMA2_1B_EVAL_BATCH_SIZE=20 \
  T5GEMMA2_1B_GROUP_TTT_BATCHES=true \
  T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT="$adjacent" \
  TEST_MODE_NUM_TASKS=10 \
  TEST_MODE_SAMPLE_SEED=42 \
  T5GEMMA2_1B_GRID_TTT_ITEMS="$ttt_items" \
  T5GEMMA2_1B_GRID_INFERENCE_ITEMS="$inf_items" \
  T5GEMMA2_1B_MAX_INPUT_LENGTH=8192 \
  T5GEMMA2_1B_MAX_TARGET_LENGTH=1024 \
  T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024 \
  T5GEMMA2_1B_LEFT_TRUNCATION=true \
  T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true \
  T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none \
  PRESERVE_FINETUNED_MODEL=false \
  scripts/run_t5gemma2_1b_support_reduction_real1color.sh
}

# Fair support-mode comparison: keep effective training batch size 2.
run_condition "20260613_tokenmatch8192_color_row_bs2_10task" "color_row" 2 1 1852 262 false
run_condition "20260613_tokenmatch8192_real1_color_row_bs2_10task" "real1_color_row" 2 1 973 116 false
run_condition "20260613_tokenmatch8192_real2_color_row_bs2_10task" "real2_color_row" 2 1 661 72 false
run_condition "20260613_tokenmatch8192_support1_half_bs2_10task" "support1_half" 2 1 1276 173 false
run_condition "20260613_tokenmatch8192_support1_random_half_bs2_10task" "support1_random_half" 2 1 1287 175 false
run_condition "20260613_tokenmatch8192_smart_color_row_bs2_10task" "smart_color_row" 2 1 998 122 false
run_condition "20260613_tokenmatch8192_mixed_color_row_bs2_10task" "mixed_color_row" 2 1 1254 155 false

# Pairbatch hypothesis: same token-matched color-row budget, larger grouped batches.
run_condition "20260613_tokenmatch8192_color_row_bs4_pairbatch_10task" "color_row" 4 1 1852 262 true
