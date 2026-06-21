#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/t5gemma2_1b_arcmega_good10k_${STAMP}}"

BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
PRETRAIN_DATASET="${PRETRAIN_DATASET:-mindware/arc-agi-mega}"
PRETRAIN_SUBDIR="${PRETRAIN_SUBDIR:-t5gemma2_1b_numericchars_arcmega_good10k_${STAMP}}"
CHECKPOINT="$MODEL_BASE/$PRETRAIN_SUBDIR"

ARC15_DATA="${ARC15_DATA:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
ARC15_SOLUTIONS="${ARC15_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
ARC15_HARD10_TASK_IDS="${ARC15_HARD10_TASK_IDS:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"

HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
HOLDOUT_IDS_FILE="${HOLDOUT_IDS_FILE:-$HOLDOUT_DIR/holdout_ids.txt}"

cd "$ROOT_DIR"
mkdir -p "$RUN_ROOT" "$MODEL_BASE"
exec > >(tee -a "$RUN_ROOT/queue.log") 2>&1

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing required file: $path" >&2
    exit 1
  fi
}

has_model_weights() {
  local path="$1"
  [[ -f "$path/adapter_model.safetensors" || -f "$path/model.safetensors" || -f "$path/model.safetensors.index.json" || -f "$path/pytorch_model.bin" ]]
}

base_env() {
  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export PYTHONUNBUFFERED=1
  export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
  export ARC_DISABLE_UNSLOTH_IMPORT=1
  export T5GEMMA2_1B_FAST_BACKEND=transformers
  export TOKENIZERS_PARALLELISM=false
  export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
  export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_datasets_cache}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
  mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"
}

wandb_env() {
  local name="$1"
  local job_type="$2"
  local dir="$3"
  export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-t5gemma2-1b-arcmega-good10k-$STAMP}"
  export WANDB_GROUP="$WANDB_RUN_GROUP"
  export WANDB_NAME="$name"
  export WANDB_RUN_NAME="$name"
  export WANDB_JOB_TYPE="$job_type"
  export WANDB_DIR="$dir/wandb"
  mkdir -p "$WANDB_DIR"
}

run_pretrain() {
  local phase_root="$RUN_ROOT/pretrain"
  mkdir -p "$phase_root/logs" "$phase_root/training_logs" "$phase_root/reload"

  base_env
  wandb_env "t5gemma2-1b-arcmega-good10k-pretrain-$STAMP" "pretrain" "$phase_root"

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

  export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc
  export MODEL_PATHS="$BASE_MODEL"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$BASE_MODEL"
  export T5GEMMA2_1B_TTT_ENABLED=false
  export T5GEMMA2_1B_AIRV_ENABLED=false
  export T5GEMMA2_1B_TTT_ITEMS=0
  export T5GEMMA2_1B_INFERENCE_ITEMS=0

  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$phase_root/logs"
  export ARC_TRAINING_LOG_DIR="$phase_root/training_logs"
  export RELOAD_PATH="$phase_root/reload"

  export PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-50000}"
  export PRETRAINING_STEPS="${PRETRAINING_STEPS:-10000}"
  export PRETRAINING_VERBOSE="${PRETRAINING_VERBOSE:-1}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$PRETRAIN_SUBDIR"
  export T5GEMMA2_1B_NVARC_HF_DATASET="$PRETRAIN_DATASET"
  export T5GEMMA2_1B_NVARC_HF_ARC_SOURCE=arc_json
  export T5GEMMA2_1B_NVARC_HF_ARC_JSON_PROMPT_FORMAT=digits_holdout
  export T5GEMMA2_1B_NVARC_HF_ARC_JSON_APPLY_AUGS=false
  export T5GEMMA2_1B_NVARC_HF_ARC_JSON_VARIANTS_PER_TASK=1
  export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER="${T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER:-4096}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SEED="${T5GEMMA2_1B_NVARC_PRETRAIN_SEED:-42}"
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=true

  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=last
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=1
  export T5GEMMA2_1B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER=false

  export T5GEMMA2_1B_MAX_INPUT_LENGTH=2048
  export T5GEMMA2_1B_MAX_TARGET_LENGTH=1024
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE=2
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=1
  export T5GEMMA2_1B_LEARNING_RATE=5e-5
  export T5GEMMA2_1B_WEIGHT_DECAY=0.01
  export T5GEMMA2_1B_WARMUP_RATIO=0.03
  export T5GEMMA2_1B_LORA_R=16
  export T5GEMMA2_1B_LORA_ALPHA=32
  export T5GEMMA2_1B_LORA_DROPOUT=0.1
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=false
  export T5GEMMA2_1B_LORA_MODULES_TO_SAVE=
  export T5GEMMA2_1B_SAVE_STEPS=1000
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_SAVE_OPTIMIZER=false
  export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-12}"
  export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-30}"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  cat > "$phase_root/experiment_manifest.txt" <<EOF
phase=pretrain
base_model=$BASE_MODEL
checkpoint=$CHECKPOINT
dataset=$PRETRAIN_DATASET
arc_source=arc_json
prompt_format=digits_holdout
pretraining_examples=$PRETRAINING_EXAMPLES
pretraining_steps=$PRETRAINING_STEPS
max_input_length=$T5GEMMA2_1B_MAX_INPUT_LENGTH
max_target_length=$T5GEMMA2_1B_MAX_TARGET_LENGTH
train_batch_size=$T5GEMMA2_1B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS
gradient_checkpointing=$T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING
learning_rate=$T5GEMMA2_1B_LEARNING_RATE
lora_modules_to_save=${T5GEMMA2_1B_LORA_MODULES_TO_SAVE:-}
EOF

  echo "======================================================================"
  echo "[$(date -Is)] T5Gemma2 1B arc-agi-mega good-10k pretrain"
  echo "run_root=$RUN_ROOT"
  echo "checkpoint=$CHECKPOINT"
  echo "dataset=$PRETRAIN_DATASET arc_source=arc_json prompt=digits_holdout"
  echo "settings: steps=$PRETRAINING_STEPS examples=$PRETRAINING_EXAMPLES input=2048 target=1024 bs=2 ga=1 lr=5e-5"
  echo "======================================================================"

  if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "DRY_RUN=true; skipping pretrain launch."
    return 0
  fi

  "$PYTHON_BIN" -m src.main 2>&1 | tee "$phase_root/pretrain.log"
}

run_eval() {
  local label="$1"
  local data_path="$2"
  local solutions_path="$3"
  local task_ids="$4"
  local num_tasks="$5"
  local ttt_items="$6"
  local inf_per_item="$7"
  local train_bs="$8"
  local grad_acc="$9"
  local eval_bs="${10}"
  local max_input="${11}"
  local total_hours="${12}"

  local phase_root="$RUN_ROOT/eval_${label}"
  mkdir -p "$phase_root/logs" "$phase_root/training_logs" "$phase_root/reload"

  base_env
  wandb_env "t5gemma2-1b-arcmega-good10k-${label}-$STAMP" "eval-ttt-airv" "$phase_root"

  export RUN_NAME="t5gemma2_1b_arcmega_good10k_${label}_${STAMP}"
  export DATA_PATH="$data_path"
  export ARC_DATA_PATH="$data_path"
  export SOLUTIONS_PATH="$solutions_path"
  export TEST_MODE=true
  export DETECT_TEST_MODE_ID=false
  export TEST_MODE_TASK_IDS="$task_ids"
  export TEST_MODE_NUM_TASKS="$num_tasks"
  export TEST_MODE_SAMPLE_SEED=42
  export TEST_MODE_TTT_ITEMS="$ttt_items"
  export TEST_MODE_INFERENCE_ITEMS="$inf_per_item"
  export GLOBAL_TTT_ENABLED=true
  unset ARC_PRETRAIN_ONLY
  unset ARC_EXIT_AFTER_PRETRAINING
  export SE=1

  export MODEL_CONFIG_MODULES=t5gemma2_1b_numericchars_nvarc_ttt_airv_grid
  export MODEL_PATHS="$CHECKPOINT"
  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$CHECKPOINT"
  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$phase_root/logs"
  export ARC_TRAINING_LOG_DIR="$phase_root/training_logs"
  export RELOAD_PATH="$phase_root/reload"

  export PRETRAINING_EXAMPLES=0
  export PRETRAINING_STEPS=0
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES=0
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS=0
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=false

  export T5GEMMA2_1B_TTT_ENABLED=true
  export T5GEMMA2_1B_AIRV_ENABLED=true
  export T5GEMMA2_1B_PUBLIC_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_PRIVATE_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_PUBLIC_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$inf_per_item"
  export T5GEMMA2_1B_PRIVATE_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$inf_per_item"
  export T5GEMMA2_1B_GRID_TTT_ITEMS_PER_GROUP="$ttt_items"
  export T5GEMMA2_1B_GRID_INFERENCE_ITEMS_PER_TEST_ITEM="$inf_per_item"
  export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_INFERENCE_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true
  export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
  export T5GEMMA2_1B_TASK_GROUP_SIZE=1
  export T5GEMMA2_1B_GROUP_ITEMIZED_TEST_ITEMS=true
  export T5GEMMA2_1B_REUSE_FINETUNED_BASE_BETWEEN_GROUPS=false
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=false
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=false

  export T5GEMMA2_1B_MAX_INPUT_LENGTH="$max_input"
  export T5GEMMA2_1B_MAX_TARGET_LENGTH=1024
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH=1024
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_GENERATION_USE_CACHE=false
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$train_bs"
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$grad_acc"
  export T5GEMMA2_1B_EVAL_BATCH_SIZE="$eval_bs"
  export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=false
  export T5GEMMA2_1B_MAX_TOKENS_PER_BATCH=120000
  export T5GEMMA2_1B_DYNAMIC_MAX_BATCH_SIZE=128
  export T5GEMMA2_1B_LEARNING_RATE=5e-5
  export T5GEMMA2_1B_WEIGHT_DECAY=0.01
  export T5GEMMA2_1B_WARMUP_RATIO=0.03
  export T5GEMMA2_1B_LORA_R=16
  export T5GEMMA2_1B_LORA_ALPHA=32
  export T5GEMMA2_1B_LORA_DROPOUT=0.1
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD="${EVAL_TRAIN_EMBEDDINGS_AND_LM_HEAD:-true}"
  export T5GEMMA2_1B_LORA_MODULES_TO_SAVE="${EVAL_LORA_MODULES_TO_SAVE:-embed_tokens,lm_head}"
  export T5GEMMA2_1B_SAVE_STEPS=1000
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_SAVE_OPTIMIZER=false
  export TOTAL_TIME_HOURS="$total_hours"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  cat > "$phase_root/experiment_manifest.txt" <<EOF
phase=eval
label=$label
checkpoint=$CHECKPOINT
data_path=$DATA_PATH
solutions_path=$SOLUTIONS_PATH
task_ids=$TEST_MODE_TASK_IDS
num_tasks=$TEST_MODE_NUM_TASKS
ttt_items_per_group=$ttt_items
inference_items_per_test_item=$inf_per_item
support_pair_mode=original
max_input_length=$T5GEMMA2_1B_MAX_INPUT_LENGTH
train_batch_size=$T5GEMMA2_1B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$T5GEMMA2_1B_EVAL_BATCH_SIZE
generation_use_cache=$T5GEMMA2_1B_GENERATION_USE_CACHE
EOF

  echo "======================================================================"
  echo "[$(date -Is)] Eval $label from $CHECKPOINT"
  echo "data=$DATA_PATH"
  echo "tasks=$TEST_MODE_TASK_IDS"
  echo "settings: ttt=$ttt_items inf_per_test_item=$inf_per_item input=$max_input bs=$train_bs ga=$grad_acc eval_bs=$eval_bs"
  echo "======================================================================"

  if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "DRY_RUN=true; skipping eval launch for $label."
    return 0
  fi

  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "t5gemma2_1b_arcmega_good10k_${label}_${STAMP}" \
    --title "T5Gemma2 1B arc-agi-mega good10k ${label}" \
    --run-title "t5gemma2_1b_arcmega_good10k_${label}_combo{combo_id}" \
    2>&1 | tee "$phase_root/eval.log"

  if [[ -f submission.json ]]; then
    cp submission.json "$phase_root/submission.json"
  fi
  if [[ -d scoring_visualizations ]]; then
    mkdir -p "$phase_root/scoring_visualizations"
    cp -a scoring_visualizations/. "$phase_root/scoring_visualizations/"
  fi
}

require_file "$ARC15_DATA"
require_file "$ARC15_SOLUTIONS"
require_file "$ARC2_DATA"
require_file "$ARC2_SOLUTIONS"
require_file "$HOLDOUT_IDS_FILE"
HOLDOUT_IDS="$(paste -sd, "$HOLDOUT_IDS_FILE")"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
run_root=$RUN_ROOT
base_model=$BASE_MODEL
checkpoint=$CHECKPOINT
pretrain_dataset=$PRETRAIN_DATASET
pretrain_recipe=good10k
evals=arc15_hard10_fullsupport8192,arc2_holdout30_fullsupport8192
EOF

echo "[$(date -Is)] Queue start: T5Gemma2 1B arc-agi-mega good10k + evals"
echo "run_root=$RUN_ROOT"
echo "checkpoint=$CHECKPOINT"
echo "disk=$(df -h /media/jcole75/8T | tail -1)"

run_pretrain

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; queue validation complete."
  exit 0
fi

if ! has_model_weights "$CHECKPOINT"; then
  echo "ERROR: expected checkpoint not found or has no weights: $CHECKPOINT" >&2
  exit 1
fi

run_eval "arc15_hard10_fullsupport8192" "$ARC15_DATA" "$ARC15_SOLUTIONS" "$ARC15_HARD10_TASK_IDS" 10 500 50 1 2 20 8192 36
run_eval "arc2_holdout30_fullsupport8192" "$ARC2_DATA" "$ARC2_SOLUTIONS" "$HOLDOUT_IDS" 30 500 50 1 2 20 8192 48

echo "[$(date -Is)] Queue complete: T5Gemma2 1B arc-agi-mega good10k + evals"
