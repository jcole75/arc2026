#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/Acer/arc2026-models/pretrained}"
STAMP="${STAMP:-20260614_t5gemma1b_colorrow_bs8_in1200_multiheldout_r8_pretrain30k}"
PRETRAIN_SUBDIR="${PRETRAIN_SUBDIR:-t5gemma2_1b_numericchars_nvarc_colorrow_bs8_in1200_multiheldout_r8_pretrain30k_20260614}"
BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
PRETRAIN_BATCH_SIZE="${PRETRAIN_BATCH_SIZE:-8}"
EVAL_TRAIN_BATCH_SIZE="${EVAL_TRAIN_BATCH_SIZE:-8}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-1200}"

PRETRAIN_RUN_ROOT="$RUN_BASE/${STAMP}_pretrain"
EVAL_STAMP="${STAMP}_eval_color_row_bs${EVAL_TRAIN_BATCH_SIZE}_10task"
EVAL_RUN_ROOT="$RUN_BASE/$EVAL_STAMP"
CHECKPOINT="$MODEL_BASE/$PRETRAIN_SUBDIR"

cd "$ROOT_DIR"
mkdir -p "$PRETRAIN_RUN_ROOT" "$EVAL_RUN_ROOT" "$MODEL_BASE"

cat > "$PRETRAIN_RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
phase=pretraining
base_model=$BASE_MODEL
checkpoint=$CHECKPOINT
pretraining_steps=30000
pretraining_examples=150000
pretraining_support_pair_mode=color_row
pretraining_holdout_strategy=all
pretraining_holdouts_per_row=all
pretraining_support_reorders_per_holdout=8
pretraining_grouped_batches=true
pretraining_batch_size=$PRETRAIN_BATCH_SIZE
pretraining_gradient_accumulation_steps=1
max_input_length=$MAX_INPUT_LENGTH
max_target_length=1024
left_truncation=true
notes=From-scratch means starting from the base numericchars-dropvision checkpoint, not continuing the previous 10k-pretrained checkpoint. NVARC message support pairs are rewritten to color-row summaries during pretraining. Each source row emits leave-one-out targets with eight deterministic support-order variants, then grouped batching keeps row-local examples adjacent so a transformed task gets several updates. The prior batch-4 8192-context attempt was stopped before checkpointing because memory use was low.
EOF

cat > "$EVAL_RUN_ROOT/attention_match_plan.txt" <<EOF
stamp=$EVAL_STAMP
phase=ttt_airv_eval
checkpoint=$CHECKPOINT
reference=original_8192_ttt500_airv50_seed42
match_proxy=actual_hf_total_flos_calibrated_ttt
support_pair_mode=color_row
task_group_size=1
ttt_items_per_group=2396
inference_items_per_group=133
train_batch_size=$EVAL_TRAIN_BATCH_SIZE
gradient_accumulation_steps=1
inference_batching=dynamic_token_packed
fallback_eval_batch_size=20
max_tokens_per_batch=120000
dynamic_max_batch_size=128
max_input_length=$MAX_INPUT_LENGTH
max_target_length=1024
max_generation_length=1024
left_truncation=true
match_ttt_augmentations=true
match_ttt_augmentations_fallback=none
EOF

echo "======================================================================"
echo "[$(date -Is)] Phase 1: color_row batch-$PRETRAIN_BATCH_SIZE pretraining for 30k steps"
echo "run_root=$PRETRAIN_RUN_ROOT"
echo "base_model=$BASE_MODEL"
echo "checkpoint=$CHECKPOINT"
echo "======================================================================"

(
  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
  export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-0}"
  export ARC_DISABLE_UNSLOTH_IMPORT=1
  export T5GEMMA2_1B_FAST_BACKEND=transformers
  export TOKENIZERS_PARALLELISM=false
  export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

  export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
  export ARC_DATA_PATH="$DATA_PATH"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_NUM_TASKS=1
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS=0
  export TEST_MODE_INFERENCE_ITEMS=0
  export GLOBAL_TTT_ENABLED=false
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc
  export MODEL_PATHS="$BASE_MODEL"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$BASE_MODEL"
  export T5GEMMA2_1B_TTT_ENABLED=false
  export T5GEMMA2_1B_AIRV_ENABLED=false

  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$PRETRAIN_RUN_ROOT/logs"
  export ARC_TRAINING_LOG_DIR="$PRETRAIN_RUN_ROOT/training_logs"
  export RELOAD_PATH="$PRETRAIN_RUN_ROOT/reload"

  export PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-150000}"
  export PRETRAINING_STEPS="${PRETRAINING_STEPS:-30000}"
  export PRETRAINING_VERBOSE="${PRETRAINING_VERBOSE:-1}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$PRETRAIN_SUBDIR"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=color_row
  export T5GEMMA2_1B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=all
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=8
  export T5GEMMA2_1B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER=true
  export T5GEMMA2_1B_NVARC_HF_DATASET="${T5GEMMA2_1B_NVARC_HF_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}"
  export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER="${T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER:-4096}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SEED="${T5GEMMA2_1B_NVARC_PRETRAIN_SEED:-42}"
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=true

  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$PRETRAIN_BATCH_SIZE"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=1
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=true
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=true
  export T5GEMMA2_1B_EVAL_BATCH_SIZE=20
  export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH=1024
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING="${T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING:-true}"
  export T5GEMMA2_1B_SAVE_STEPS="${T5GEMMA2_1B_SAVE_STEPS:-5000}"
  export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
  export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-96}"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  "$PYTHON_BIN" -m src.main
) 2>&1 | tee "$PRETRAIN_RUN_ROOT/pretrain.log"

if [[ ! -d "$CHECKPOINT" ]]; then
  echo "Expected checkpoint directory was not created: $CHECKPOINT" >&2
  exit 1
fi

if ! find "$CHECKPOINT" -maxdepth 2 \( -name 'adapter_model.safetensors' -o -name 'adapter_model.bin' -o -name 'model.safetensors' -o -name 'pytorch_model.bin' \) | grep -q .; then
  echo "Checkpoint directory does not appear to contain model weights: $CHECKPOINT" >&2
  find "$CHECKPOINT" -maxdepth 2 -type f | sed 's#^#  #'
  exit 1
fi

echo "======================================================================"
echo "[$(date -Is)] Phase 2: color_row batch-$EVAL_TRAIN_BATCH_SIZE TTT/AIRV eval from 30k checkpoint"
echo "run_root=$EVAL_RUN_ROOT"
echo "checkpoint=$CHECKPOINT"
echo "======================================================================"

(
  export ROOT_DIR
  export PYTHON_BIN
  export PYTHONUNBUFFERED=1
  export RUN_ROOT="$EVAL_RUN_ROOT"
  export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-0}"
  export T5GEMMA2_1B_SUPPORT_STAMP="$EVAL_STAMP"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$CHECKPOINT"
  export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE=color_row
  export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE=color_row
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$EVAL_TRAIN_BATCH_SIZE"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=1
  export T5GEMMA2_1B_TASK_GROUP_SIZE=1
  export T5GEMMA2_1B_EVAL_BATCH_SIZE=20
  export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=true
  export T5GEMMA2_1B_MAX_TOKENS_PER_BATCH=120000
  export T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE=128
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=true
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=true
  export TEST_MODE_NUM_TASKS=10
  export TEST_MODE_SAMPLE_SEED=42
  export T5GEMMA2_1B_GRID_TTT_ITEMS=2396
  export T5GEMMA2_1B_GRID_INFERENCE_ITEMS=133
  export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH=1024
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
  export PRESERVE_FINETUNED_MODEL=false
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
  "$ROOT_DIR/scripts/run_t5gemma2_1b_support_reduction_real1color.sh"
) 2>&1 | tee "$EVAL_RUN_ROOT/eval_wrapper.log"

echo "[$(date -Is)] Completed color_row bs4 pretrain30k + eval pipeline"
