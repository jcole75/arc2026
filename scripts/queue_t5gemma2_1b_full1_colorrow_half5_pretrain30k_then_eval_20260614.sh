#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/Acer/arc2026-models/pretrained}"

STAMP="${STAMP:-20260614_t5gemma1b_full1_colorrow_half5_in4096_pretrain30k}"
PRETRAIN_SUBDIR="${PRETRAIN_SUBDIR:-t5gemma2_1b_numericchars_nvarc_full1_colorrow_half5_in4096_pretrain30k_20260614}"
BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
SUPPORT_MODE="${SUPPORT_MODE:-fit_full1_colorrow_half5}"

PRETRAIN_BATCH_SIZE="${PRETRAIN_BATCH_SIZE:-4}"
PRETRAIN_GRAD_ACC="${PRETRAIN_GRAD_ACC:-1}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-4096}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-150000}"
PRETRAINING_STEPS="${PRETRAINING_STEPS:-30000}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"

EVAL_CHECKPOINTS="${EVAL_CHECKPOINTS:-checkpoint-10000 checkpoint-15000 final}"
EVAL_TRAIN_BATCH_SIZE="${EVAL_TRAIN_BATCH_SIZE:-2}"
EVAL_GRAD_ACC="${EVAL_GRAD_ACC:-2}"
EVAL_TTT_ITEMS="${EVAL_TTT_ITEMS:-1069}"
EVAL_INFERENCE_ITEMS="${EVAL_INFERENCE_ITEMS:-50}"
EVAL_NUM_TASKS="${EVAL_NUM_TASKS:-10}"
EVAL_SAMPLE_SEED="${EVAL_SAMPLE_SEED:-42}"

PRETRAIN_RUN_ROOT="$RUN_BASE/${STAMP}_pretrain"
CHECKPOINT="$MODEL_BASE/$PRETRAIN_SUBDIR"

has_model_weights() {
  local path="$1"
  find "$path" -maxdepth 2 \( \
    -name 'adapter_model.safetensors' -o \
    -name 'adapter_model.bin' -o \
    -name 'model.safetensors' -o \
    -name 'pytorch_model.bin' \
  \) | grep -q .
}

cd "$ROOT_DIR"
mkdir -p "$PRETRAIN_RUN_ROOT" "$MODEL_BASE"

cat > "$PRETRAIN_RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
phase=pretraining
base_model=$BASE_MODEL
checkpoint=$CHECKPOINT
support_mode=$SUPPORT_MODE
pretraining_steps=$PRETRAINING_STEPS
pretraining_examples=$PRETRAINING_EXAMPLES
pretraining_support_pair_mode=$SUPPORT_MODE
pretraining_holdout_strategy=all
pretraining_holdouts_per_row=all
pretraining_support_reorders_per_holdout=8
pretraining_grouped_batches=true
pretraining_batch_size=$PRETRAIN_BATCH_SIZE
pretraining_gradient_accumulation_steps=$PRETRAIN_GRAD_ACC
learning_rate=$LEARNING_RATE
max_input_length=$MAX_INPUT_LENGTH
max_target_length=$MAX_TARGET_LENGTH
left_truncation=true
notes=Each prompt keeps the final query on the right, appends one deterministic full support immediately before it, rewrites other supports as color rows, and injects one deterministic contiguous random-half support on about 5 percent of records when another support is available.
EOF

echo "======================================================================"
echo "[$(date -Is)] Phase 1: $SUPPORT_MODE pretraining"
echo "run_root=$PRETRAIN_RUN_ROOT"
echo "base_model=$BASE_MODEL"
echo "checkpoint=$CHECKPOINT"
echo "steps=$PRETRAINING_STEPS examples=$PRETRAINING_EXAMPLES batch=$PRETRAIN_BATCH_SIZE grad_acc=$PRETRAIN_GRAD_ACC lr=$LEARNING_RATE max_input=$MAX_INPUT_LENGTH"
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

  export PRETRAINING_EXAMPLES="$PRETRAINING_EXAMPLES"
  export PRETRAINING_STEPS="$PRETRAINING_STEPS"
  export PRETRAINING_VERBOSE="${PRETRAINING_VERBOSE:-1}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$PRETRAIN_SUBDIR"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE="$SUPPORT_MODE"
  export T5GEMMA2_1B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=all
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=8
  export T5GEMMA2_1B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER=true
  export T5GEMMA2_1B_NVARC_HF_DATASET="${T5GEMMA2_1B_NVARC_HF_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}"
  export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER="${T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER:-4096}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SEED="${T5GEMMA2_1B_NVARC_PRETRAIN_SEED:-42}"
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=true

  export T5GEMMA2_1B_LEARNING_RATE="$LEARNING_RATE"
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$PRETRAIN_BATCH_SIZE"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$PRETRAIN_GRAD_ACC"
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=true
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=true
  export T5GEMMA2_1B_EVAL_BATCH_SIZE=20
  export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING="${T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING:-true}"
  export T5GEMMA2_1B_SAVE_STEPS="${T5GEMMA2_1B_SAVE_STEPS:-5000}"
  export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-6}"
  export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-96}"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  "$PYTHON_BIN" -m src.main
) 2>&1 | tee "$PRETRAIN_RUN_ROOT/pretrain.log"

echo "======================================================================"
echo "[$(date -Is)] Phase 2: checkpoint evals"
echo "eval_checkpoints=$EVAL_CHECKPOINTS"
echo "======================================================================"

for step_name in $EVAL_CHECKPOINTS; do
  if [[ "$step_name" == "final" ]]; then
    eval_checkpoint="$CHECKPOINT"
    label="final"
  else
    eval_checkpoint="$CHECKPOINT/$step_name"
    label="${step_name#checkpoint-}"
  fi

  if [[ ! -d "$eval_checkpoint" ]]; then
    echo "[$(date -Is)] Skipping missing eval checkpoint: $eval_checkpoint"
    continue
  fi
  if ! has_model_weights "$eval_checkpoint"; then
    echo "[$(date -Is)] Skipping eval checkpoint without model weights: $eval_checkpoint"
    continue
  fi

  eval_stamp="${STAMP}_eval_${label}_${SUPPORT_MODE}_10task"
  eval_root="$RUN_BASE/$eval_stamp"
  mkdir -p "$eval_root"

  echo "======================================================================"
  echo "[$(date -Is)] Eval checkpoint=$eval_checkpoint"
  echo "run_root=$eval_root"
  echo "ttt=$EVAL_TTT_ITEMS inf=$EVAL_INFERENCE_ITEMS batch=$EVAL_TRAIN_BATCH_SIZE grad_acc=$EVAL_GRAD_ACC max_input=$MAX_INPUT_LENGTH"
  echo "======================================================================"

  (
    export RUN_ROOT="$eval_root"
    export T5GEMMA2_1B_SUPPORT_STAMP="$eval_stamp"
    export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$eval_checkpoint"
    export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$SUPPORT_MODE"
    export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$SUPPORT_MODE"
    export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$EVAL_TRAIN_BATCH_SIZE"
    export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$EVAL_GRAD_ACC"
    export T5GEMMA2_1B_TASK_GROUP_SIZE=1
    export T5GEMMA2_1B_EVAL_BATCH_SIZE=20
    export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=true
    export T5GEMMA2_1B_MAX_TOKENS_PER_BATCH=120000
    export T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE=128
    export T5GEMMA2_1B_GROUP_TTT_BATCHES=true
    export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=true
    export TEST_MODE_NUM_TASKS="$EVAL_NUM_TASKS"
    export TEST_MODE_SAMPLE_SEED="$EVAL_SAMPLE_SEED"
    export T5GEMMA2_1B_GRID_TTT_ITEMS="$EVAL_TTT_ITEMS"
    export T5GEMMA2_1B_GRID_INFERENCE_ITEMS="$EVAL_INFERENCE_ITEMS"
    export T5GEMMA2_1B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
    export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
    export T5GEMMA2_1B_MAX_GENERATION_LENGTH="$MAX_TARGET_LENGTH"
    export T5GEMMA2_1B_LEFT_TRUNCATION=true
    export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true
    export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
    export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=true
    export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-0}"
    bash "$ROOT_DIR/scripts/run_t5gemma2_1b_support_reduction_real1color.sh"
  ) 2>&1 | tee "$eval_root/eval.log"
done

echo "[$(date -Is)] Completed $SUPPORT_MODE pretraining/eval pipeline."
