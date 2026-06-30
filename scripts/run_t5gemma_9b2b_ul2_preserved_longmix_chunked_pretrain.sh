#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
T5GEMMA_MODEL_BASE="${T5GEMMA_MODEL_BASE:-/media/jcole75/8T/arc2026-models/t5gemma}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/media/jcole75/8T/hf_cache}"

SOURCE_MODEL="${SOURCE_MODEL:-google/t5gemma-9b-2b-ul2-it}"
NUMERIC_TOKENIZER_REPO="${NUMERIC_TOKENIZER_REPO:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
NUMERIC_MODEL_DIR="${NUMERIC_MODEL_DIR:-$T5GEMMA_MODEL_BASE/t5gemma-9b-2b-ul2-it-numericchars-ul2preserved}"
BASE_MODEL_INITIAL="${BASE_MODEL_INITIAL:-${BASE_MODEL:-$NUMERIC_MODEL_DIR}}"

TOTAL_EXAMPLES="${TOTAL_EXAMPLES:-15000000}"
CHUNK_EXAMPLES="${CHUNK_EXAMPLES:-100000}"
INITIAL_COMPLETED_EXAMPLES="${INITIAL_COMPLETED_EXAMPLES:-0}"
INITIAL_COMPLETED_STEPS="${INITIAL_COMPLETED_STEPS:-0}"
CHUNK_INDEX_OFFSET="${CHUNK_INDEX_OFFSET:-0}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-1}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
SAVE_STEPS="${SAVE_STEPS:-}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-8192}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-linear}"
OPTIMIZER="${OPTIMIZER:-adafactor}"
RUN_ID="${RUN_ID:-t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_${STAMP}}"
RUN_ROOT_BASE="${RUN_ROOT_BASE:-$RUN_BASE/$RUN_ID}"
MODEL_ROOT="${MODEL_ROOT:-$MODEL_BASE/$RUN_ID}"
STATE_DIR="$RUN_ROOT_BASE/state"
CURRENT_MODEL_FILE="$STATE_DIR/current_model.txt"
STOP_AFTER_CHUNK="${STOP_AFTER_CHUNK:-0}"
STOP_AFTER_CURRENT_FILE="$STATE_DIR/stop_after_current_chunk"
PRETRAIN_WANDB_RUN_ID="${LONG_PRETRAIN_WANDB_RUN_ID:-${RUN_ID}_pretrain}"

PRETRAIN_MIXTURE_JSON_DEFAULT='[
  {
    "name": "arcmega",
    "dataset_name": "mindware/arc-agi-mega",
    "weight": 0.70,
    "arc_source": "arc_json",
    "arc_json": {
      "prompt_format": "digits_holdout",
      "apply_augs": false,
      "variants_per_task": 1,
      "train_pairs_as_tests": true,
      "support_pack_policy": "anchor_then_left_trunc",
      "holdouts_per_row": "all",
      "holdout_strategy": "all"
    }
  },
  {
    "name": "arcgen_v2",
    "dataset_name": "mindware/nvarc-arc-gen-v2-addon",
    "weight": 0.05,
    "arc_source": "nvarc_messages",
    "support_pair_mode": "original",
    "support_pack_policy": "anchor_then_left_trunc",
    "max_support_pairs": -1,
    "holdouts_per_row": "all",
    "holdout_strategy": "all",
    "support_reorders_per_holdout": 1
  },
  {
    "name": "nvarc_rebuilt",
    "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
    "weight": 0.25,
    "arc_source": "nvarc_messages",
    "support_pair_mode": "original",
    "support_pack_policy": "anchor_then_left_trunc",
    "max_support_pairs": -1,
    "holdouts_per_row": "all",
    "holdout_strategy": "all",
    "support_reorders_per_holdout": 1
  }
]'
PRETRAIN_MIXTURE_JSON="${T5GEMMA_9B2B_NVARC_HF_SOURCES_JSON:-${T5GEMMA2_1B_NVARC_HF_SOURCES_JSON:-$PRETRAIN_MIXTURE_JSON_DEFAULT}}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT_BASE" "$MODEL_ROOT" "$STATE_DIR" "$T5GEMMA_MODEL_BASE" "$HF_CACHE_DIR"
exec > >(tee -a "$RUN_ROOT_BASE/chunked_pretrain.log") 2>&1

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  :
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export HF_HOME="${HF_HOME:-$HF_CACHE_DIR}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_CACHE_DIR/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_CACHE_DIR/transformers}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_CACHE_DIR/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_CACHE_DIR/xet}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$HF_HUB_CACHE" "$HF_XET_CACHE"

has_model_weights() {
  local path="$1"
  [[ -f "$path/adapter_model.safetensors" || -f "$path/adapter_model.bin" || -f "$path/model.safetensors" || -f "$path/model.safetensors.index.json" || -f "$path/pytorch_model.bin" ]]
}

prepare_numeric_model_if_needed() {
  if [[ "${FORCE_PREPARE_NUMERIC_MODEL:-false}" =~ ^(1|true|yes|on)$ || ! -f "$NUMERIC_MODEL_DIR/config.json" || ! -f "$NUMERIC_MODEL_DIR/model.safetensors.index.json" ]]; then
    echo "[$(date -Is)] Preparing UL2-preserving numericchars checkpoint: $NUMERIC_MODEL_DIR"
    prepare_args=(
      "$ROOT_DIR/scripts/prepare_t5gemma2_numericchars_dropvision.py"
      --source-model "$SOURCE_MODEL"
      --numeric-tokenizer-repo "$NUMERIC_TOKENIZER_REPO"
      --tokenizer-mode preserve_ul2_numericchars
      --preserved-unused-count "${PRESERVED_UNUSED_COUNT:-100}"
      --preserved-lowercase-tokens "${PRESERVED_LOWERCASE_TOKENS:-abcdefghij}"
      --model-max-length "$MAX_INPUT_LENGTH"
      --output-dir "$NUMERIC_MODEL_DIR"
      --cache-dir "$HF_CACHE_DIR"
    )
    if [[ -e "$NUMERIC_MODEL_DIR" ]]; then
      prepare_args+=(--force)
    fi
    "$PYTHON_BIN" "${prepare_args[@]}"
  else
    echo "[$(date -Is)] Reusing UL2-preserving numericchars checkpoint: $NUMERIC_MODEL_DIR"
  fi
}

BASE_PRETRAIN_SEED="${BASE_PRETRAIN_SEED:-${T5GEMMA_9B2B_NVARC_PRETRAIN_SEED:-42}}"
PRETRAIN_SEED_STRIDE="${PRETRAIN_SEED_STRIDE:-1009}"

if (( TRAIN_BATCH_SIZE < 1 || GRAD_ACC < 1 || NUM_PROCESSES < 1 )); then
  echo "ERROR: TRAIN_BATCH_SIZE, GRAD_ACC, and NUM_PROCESSES must be positive." >&2
  exit 1
fi
if (( TOTAL_EXAMPLES < 1 || CHUNK_EXAMPLES < 1 )); then
  echo "ERROR: TOTAL_EXAMPLES and CHUNK_EXAMPLES must be positive." >&2
  exit 1
fi
if [[ ! "$BASE_PRETRAIN_SEED" =~ ^-?[0-9]+$ || ! "$PRETRAIN_SEED_STRIDE" =~ ^[0-9]+$ || "$PRETRAIN_SEED_STRIDE" == "0" ]]; then
  echo "ERROR: BASE_PRETRAIN_SEED must be an integer and PRETRAIN_SEED_STRIDE must be a positive integer." >&2
  exit 1
fi

prepare_numeric_model_if_needed

global_batch=$(( TRAIN_BATCH_SIZE * GRAD_ACC * NUM_PROCESSES ))
initial_remaining=$(( TOTAL_EXAMPLES - INITIAL_COMPLETED_EXAMPLES ))
if (( initial_remaining < 0 )); then
  initial_remaining=0
fi
planned_new_chunks=$(( (initial_remaining + CHUNK_EXAMPLES - 1) / CHUNK_EXAMPLES ))
total_chunks=$(( CHUNK_INDEX_OFFSET + planned_new_chunks ))
current_model="$BASE_MODEL_INITIAL"
completed_examples="$INITIAL_COMPLETED_EXAMPLES"
completed_steps="$INITIAL_COMPLETED_STEPS"
completed_chunks="$CHUNK_INDEX_OFFSET"
if [[ -s "$STATE_DIR/progress.tsv" ]]; then
  completed_chunks="$(awk 'NF && $1 ~ /^[0-9]+$/ {c=$1} END {print c+0}' "$STATE_DIR/progress.tsv")"
  completed_examples="$(awk 'NF && $1 ~ /^[0-9]+$/ {e=$2} END {print e+0}' "$STATE_DIR/progress.tsv")"
  completed_steps="$(awk 'NF && $1 ~ /^[0-9]+$/ {s=$4} END {print s+0}' "$STATE_DIR/progress.tsv")"
fi
if [[ -f "$CURRENT_MODEL_FILE" ]]; then
  current_model="$(<"$CURRENT_MODEL_FILE")"
fi

cat > "$RUN_ROOT_BASE/manifest.txt" <<EOF
run_id=$RUN_ID
stamp=$STAMP
root_dir=$ROOT_DIR
run_root=$RUN_ROOT_BASE
model_root=$MODEL_ROOT
source_model=$SOURCE_MODEL
numeric_model_dir=$NUMERIC_MODEL_DIR
base_model_initial=$BASE_MODEL_INITIAL
total_examples=$TOTAL_EXAMPLES
chunk_examples=$CHUNK_EXAMPLES
initial_completed_examples=$INITIAL_COMPLETED_EXAMPLES
initial_completed_steps=$INITIAL_COMPLETED_STEPS
chunk_index_offset=$CHUNK_INDEX_OFFSET
global_batch=$global_batch
train_batch_size=$TRAIN_BATCH_SIZE
grad_acc=$GRAD_ACC
num_processes=$NUM_PROCESSES
max_input_length=$MAX_INPUT_LENGTH
max_target_length=$MAX_TARGET_LENGTH
optimizer=$OPTIMIZER
learning_rate=$LEARNING_RATE
weight_decay=$WEIGHT_DECAY
warmup_ratio=$WARMUP_RATIO
lr_scheduler_type=$LR_SCHEDULER_TYPE
base_pretrain_seed=$BASE_PRETRAIN_SEED
pretrain_seed_stride=$PRETRAIN_SEED_STRIDE
pretrain_wandb_run_id=$PRETRAIN_WANDB_RUN_ID
mixture=$PRETRAIN_MIXTURE_JSON
EOF

echo "======================================================================"
echo "[$(date -Is)] Chunked T5Gemma 9B/2B UL2 preserved long-mix full-FT pretraining"
echo "run_id=$RUN_ID"
echo "total_examples=$TOTAL_EXAMPLES chunk_examples=$CHUNK_EXAMPLES chunks=$total_chunks"
echo "resume_completed_examples=$completed_examples resume_completed_steps=$completed_steps completed_chunks=$completed_chunks"
echo "batch=$TRAIN_BATCH_SIZE grad_acc=$GRAD_ACC processes=$NUM_PROCESSES global_batch=$global_batch"
echo "optimizer=$OPTIMIZER lr=$LEARNING_RATE weight_decay=$WEIGHT_DECAY context=$MAX_INPUT_LENGTH target=$MAX_TARGET_LENGTH"
echo "base_pretrain_seed=$BASE_PRETRAIN_SEED pretrain_seed_stride=$PRETRAIN_SEED_STRIDE"
echo "model_root=$MODEL_ROOT"
echo "======================================================================"

for ((chunk=completed_chunks + 1; chunk<=total_chunks; chunk++)); do
  remaining=$(( TOTAL_EXAMPLES - completed_examples ))
  if (( remaining <= 0 )); then
    break
  fi
  this_examples=$CHUNK_EXAMPLES
  if (( remaining < this_examples )); then
    this_examples=$remaining
  fi
  this_steps=$(( (this_examples + global_batch - 1) / global_batch ))
  this_save_steps="${SAVE_STEPS:-$this_steps}"
  chunk_name="$(printf 'chunk_%04d' "$chunk")"
  chunk_run_root="$RUN_ROOT_BASE/$chunk_name"
  chunk_subdir="$RUN_ID/$chunk_name"
  chunk_model="$MODEL_BASE/$chunk_subdir"
  chunk_seed=$(( BASE_PRETRAIN_SEED + (chunk - 1) * PRETRAIN_SEED_STRIDE ))

  echo "----------------------------------------------------------------------"
  echo "[$(date -Is)] Starting $chunk_name/$total_chunks"
  echo "base_model=$current_model"
  echo "examples=$this_examples steps=$this_steps save_steps=$this_save_steps data_seed=$chunk_seed"
  echo "output=$chunk_model"
  echo "----------------------------------------------------------------------"

  mkdir -p "$chunk_run_root/pretrain/logs" "$chunk_run_root/pretrain/training_logs"

  export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma9b2b-fullft}"
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$RUN_ID}"
  export WANDB_GROUP="$WANDB_RUN_GROUP"
  export WANDB_NAME="${WANDB_NAME:-${RUN_ID}_pretrain}"
  export WANDB_RUN_NAME="$WANDB_NAME"
  export WANDB_RUN_ID="$PRETRAIN_WANDB_RUN_ID"
  export WANDB_RESUME="${WANDB_RESUME:-allow}"
  export WANDB_JOB_TYPE=pretrain
  export WANDB_DIR="$chunk_run_root/wandb"
  mkdir -p "$WANDB_DIR"

  export DATA_PATH="${PRETRAIN_DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
  export ARC_DATA_PATH="$DATA_PATH"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_NUM_TASKS=1
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS=0
  export TEST_MODE_INFERENCE_ITEMS=0
  export GLOBAL_TTT_ENABLED=false
  export ARC_PRETRAIN_ONLY=1
  export ARC_EXIT_AFTER_PRETRAINING=1
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma_9b2b_ul2_it_numericchars_nvarc
  export MODEL_PATHS="$current_model"
  export T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH="$current_model"
  export T5GEMMA_9B2B_FAST_BACKEND=transformers

  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$chunk_run_root/pretrain/logs"
  export ARC_TRAINING_LOG_DIR="$chunk_run_root/pretrain/training_logs"
  export RELOAD_PATH="$chunk_run_root/pretrain/reload"

  export PRETRAINING_EXAMPLES="$this_examples"
  export PRETRAINING_STEPS="$this_steps"
  export PRETRAINING_SEED="$chunk_seed"
  export ARC_PRETRAIN_CHUNK_DATA_SEED="$chunk_seed"
  export ARC_GLOBAL_STEP_OFFSET="$completed_steps"
  export ARC_GLOBAL_EXAMPLE_OFFSET="$completed_examples"
  export ARC_PRETRAIN_CHUNK_INDEX="$chunk"
  export ARC_PRETRAIN_TOTAL_CHUNKS="$total_chunks"

  export T5GEMMA_9B2B_NVARC_PRETRAIN_EXAMPLES="$this_examples"
  export T5GEMMA_9B2B_NVARC_PRETRAIN_STEPS="$this_steps"
  export T5GEMMA_9B2B_NVARC_PRETRAIN_SUBDIR="$chunk_subdir"
  export T5GEMMA_9B2B_NVARC_HF_SOURCES_JSON="$PRETRAIN_MIXTURE_JSON"
  export T5GEMMA_9B2B_NVARC_HF_DATASET=mindware/arc-agi-mega
  export T5GEMMA_9B2B_NVARC_HF_ARC_SOURCE=arc_json
  export T5GEMMA_9B2B_NVARC_HF_SHUFFLE_BUFFER="${T5GEMMA_9B2B_NVARC_HF_SHUFFLE_BUFFER:-8192}"
  export T5GEMMA_9B2B_NVARC_PRETRAIN_SEED="$chunk_seed"
  export T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS=true
  export T5GEMMA_9B2B_NVARC_PRETRAIN_SUPPORT_PACK_POLICY=anchor_then_left_trunc

  export T5GEMMA_9B2B_TTT_ENABLED=false
  export T5GEMMA_9B2B_AIRV_ENABLED=false
  export T5GEMMA_9B2B_TTT_ITEMS=0
  export T5GEMMA_9B2B_INFERENCE_ITEMS=0
  export T5GEMMA_9B2B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
  export T5GEMMA_9B2B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA_9B2B_MAX_GENERATION_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA_9B2B_LEFT_TRUNCATION=true
  export T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING=true
  export T5GEMMA_9B2B_TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE"
  export T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS="$GRAD_ACC"
  export T5GEMMA_9B2B_TRAIN_NUM_PROCESSES="$NUM_PROCESSES"
  export T5GEMMA_9B2B_COHORT_BATCHING=true
  export T5GEMMA_9B2B_COHORT_TASKS="${T5GEMMA_9B2B_COHORT_TASKS:-4}"
  export T5GEMMA_9B2B_EXAMPLES_PER_GROUP_PER_BATCH="${T5GEMMA_9B2B_EXAMPLES_PER_GROUP_PER_BATCH:-2}"
  export T5GEMMA_9B2B_LOAD_IN_4BIT=false
  export T5GEMMA_9B2B_LORA_ENABLED=false
  export T5GEMMA_9B2B_SAVE_ADAPTER_ONLY=false
  export T5GEMMA_9B2B_SAVE_OPTIMIZER=false
  export T5GEMMA_9B2B_OPTIMIZER="$OPTIMIZER"
  export T5GEMMA_9B2B_LEARNING_RATE="$LEARNING_RATE"
  export T5GEMMA_9B2B_WEIGHT_DECAY="$WEIGHT_DECAY"
  export T5GEMMA_9B2B_WARMUP_RATIO="$WARMUP_RATIO"
  export T5GEMMA_9B2B_LR_SCHEDULER_TYPE="$LR_SCHEDULER_TYPE"
  export T5GEMMA_9B2B_SAVE_STEPS="$this_save_steps"
  export SAVE_STEPS="$this_save_steps"
  export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"
  export PRESERVE_FINETUNED_MODEL=true
  export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-240}"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-30}"

  cat > "$chunk_run_root/pretrain/experiment_manifest.txt" <<EOF
phase=pretrain
base_model=$current_model
checkpoint_root=$chunk_model
pretraining_steps=$this_steps
pretraining_examples=$this_examples
pretraining_seed=$chunk_seed
save_steps=$this_save_steps
mixture=$PRETRAIN_MIXTURE_JSON
max_input_length=$MAX_INPUT_LENGTH
max_target_length=$MAX_TARGET_LENGTH
train_batch_size=$TRAIN_BATCH_SIZE
gradient_accumulation_steps=$GRAD_ACC
num_processes=$NUM_PROCESSES
optimizer=$OPTIMIZER
learning_rate=$LEARNING_RATE
weight_decay=$WEIGHT_DECAY
lr_scheduler_type=$LR_SCHEDULER_TYPE
warmup_ratio=$WARMUP_RATIO
global_step_offset=$ARC_GLOBAL_STEP_OFFSET
global_example_offset=$ARC_GLOBAL_EXAMPLE_OFFSET
chunk_index=$ARC_PRETRAIN_CHUNK_INDEX
total_chunks=$ARC_PRETRAIN_TOTAL_CHUNKS
save_adapter_only=false
EOF

  "$PYTHON_BIN" -m src.main 2>&1 | tee "$chunk_run_root/pretrain/pretrain.log"

  if ! has_model_weights "$chunk_model"; then
    echo "ERROR: expected model weights missing after $chunk_name: $chunk_model" >&2
    exit 1
  fi
  current_model="$chunk_model"
  printf '%s\n' "$current_model" > "$CURRENT_MODEL_FILE"
  completed_examples=$(( completed_examples + this_examples ))
  completed_steps=$(( completed_steps + this_steps ))
  printf '%s\t%s\t%s\t%s\t%s\n' "$chunk" "$completed_examples" "$this_steps" "$completed_steps" "$current_model" >> "$STATE_DIR/progress.tsv"
  echo "[$(date -Is)] Completed $chunk_name; cumulative_examples=$completed_examples cumulative_steps=$completed_steps"

  if (( STOP_AFTER_CHUNK > 0 && chunk >= STOP_AFTER_CHUNK )); then
    echo "[$(date -Is)] STOP_AFTER_CHUNK=$STOP_AFTER_CHUNK reached after $chunk_name; exiting."
    exit 0
  fi
  if [[ -f "$STOP_AFTER_CURRENT_FILE" ]]; then
    echo "[$(date -Is)] stop-after-current sentinel found; exiting after $chunk_name."
    exit 0
  fi
done

echo "[$(date -Is)] Chunked 9B/2B full-FT pretraining complete. final_model=$current_model"
