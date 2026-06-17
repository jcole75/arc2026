#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
cd "$ROOT_DIR"

# Compute-matched against the clean full-support 8192-context 10-task baseline:
#   original support, TTT=500, AIRV=50, seed=42
#
# TTT counts below are calibrated from actual Hugging Face total_flos logs:
#   full-support target: 1.029066e16 FLOPs per one-task group
#   color_row:          4.296421e12 FLOPs/example -> 2396 examples/group
#   support1_half:      5.390863e12 FLOPs/example -> 1909 examples/group
#   support1_rand_half: 5.724579e12 FLOPs/example -> 1798 examples/group
#   mixed_color_row:    6.884431e12 FLOPs/example -> 1495 examples/group
#   real1_color_row:    9.633791e12 FLOPs/example -> 1069 examples/group
#   smart_color_row:    9.514594e12 FLOPs/example -> 1082 examples/group
#   real2_color_row:    1.369703e13 FLOPs/example ->  752 examples/group
MATCH_REFERENCE="original_8192_ttt500_airv50_seed42"
MATCH_PROXY="actual_hf_total_flos_calibrated_ttt"
INFERENCE_BATCHING="dynamic_token_packed"
MAX_TOKENS_PER_BATCH="${T5GEMMA2_1B_MAX_TOKENS_PER_BATCH:-120000}"
DYNAMIC_MAX_BATCH_SIZE="${T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE:-128}"
FALLBACK_EVAL_BATCH_SIZE="${T5GEMMA2_1B_EVAL_BATCH_SIZE:-20}"

write_match_note() {
  local run_root="$1"
  local stamp="$2"
  local mode="$3"
  local batch="$4"
  local grad_acc="$5"
  local ttt_items="$6"
  local inf_items="$7"

  mkdir -p "$run_root"
  cat > "$run_root/attention_match_plan.txt" <<EOF
stamp=$stamp
reference=$MATCH_REFERENCE
match_proxy=$MATCH_PROXY
support_pair_mode=$mode
train_batch_size=$batch
gradient_accumulation_steps=$grad_acc
task_group_size=1
inference_batching=$INFERENCE_BATCHING
max_tokens_per_batch=$MAX_TOKENS_PER_BATCH
dynamic_max_batch_size=$DYNAMIC_MAX_BATCH_SIZE
fallback_eval_batch_size=$FALLBACK_EVAL_BATCH_SIZE
ttt_items=$ttt_items
inference_items=$inf_items
max_input_length=8192
max_target_length=1024
max_generation_length=1024
left_truncation=true
match_ttt_augmentations=true
match_ttt_augmentations_fallback=none
notes=FLOP-calibrated support-reduction rerun. Counts are per-group targets for group-size-1 TTT and are calibrated to the full-support baseline's observed Hugging Face total_flos per one-task group. Inference counts remain from the prior attention-proxy match and use tokenizer-truncated prompt lengths packed dynamically.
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
  echo "[$(date -Is)] attention-matched support run: stamp=$stamp mode=$mode batch=$batch grad_acc=$grad_acc task_group_size=1 dynamic_batch_tokens=$MAX_TOKENS_PER_BATCH dynamic_max_batch=$DYNAMIC_MAX_BATCH_SIZE ttt_per_group=$ttt_items inf_per_group=$inf_items adjacent=$adjacent"
  echo "======================================================================"

  RUN_ROOT="$run_root" \
  ARC_DISABLE_TQDM=0 \
  T5GEMMA2_1B_SUPPORT_STAMP="$stamp" \
  T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$mode" \
  T5GEMMA2_1B_TRAIN_BATCH_SIZE="$batch" \
  T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$grad_acc" \
  T5GEMMA2_1B_TASK_GROUP_SIZE=1 \
  T5GEMMA2_1B_EVAL_BATCH_SIZE="$FALLBACK_EVAL_BATCH_SIZE" \
  T5GEMMA2_1B_USE_DYNAMIC_BATCHING=true \
  T5GEMMA2_1B_MAX_TOKENS_PER_BATCH="$MAX_TOKENS_PER_BATCH" \
  T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE="$DYNAMIC_MAX_BATCH_SIZE" \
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

# Clean FLOP-matched comparison. The half-support modes OOM at bs4 on the
# longest task groups, so they use bs2 + grad_acc2 to keep the effective batch
# at four while cutting activation memory.
run_condition "20260613_flopsmatch8192_clean_color_row_bs4_10task" "color_row" 4 1 2396 133 true
run_condition "20260613_flopsmatch8192_clean_support1_half_bs2ga2_10task" "support1_half" 2 2 1909 54 true
run_condition "20260613_flopsmatch8192_clean_support1_random_half_bs2ga2_10task" "support1_random_half" 2 2 1798 54 true
run_condition "20260613_flopsmatch8192_clean_mixed_color_row_bs2ga2_10task" "mixed_color_row" 2 2 1495 40 true
run_condition "20260613_flopsmatch8192_clean_real1_color_row_bs2ga2_10task" "real1_color_row" 2 2 1069 24 false
run_condition "20260613_flopsmatch8192_clean_smart_color_row_bs2ga2_10task" "smart_color_row" 2 2 1082 25 false
run_condition "20260613_flopsmatch8192_clean_real2_color_row_bs2ga2_10task" "real2_color_row" 2 2 752 10 false
