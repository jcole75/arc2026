#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-t5gemma_9b2b_ul2_it_numericchars_compat_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/$RUN_NAME}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/t5gemma}"
SOURCE_MODEL="${SOURCE_MODEL:-google/t5gemma-9b-2b-ul2-it}"
NUMERIC_TOKENIZER_REPO="${NUMERIC_TOKENIZER_REPO:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
NUMERIC_MODEL_DIR="${NUMERIC_MODEL_DIR:-$MODEL_BASE/t5gemma-9b-2b-ul2-it-numericchars}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/media/jcole75/8T/hf_cache}"
ARC2_HOLDOUT_DIR="${ARC2_HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
ARC2_DATA="${ARC2_DATA:-$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$ARC2_HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
PROBE_TASK_IDS_DEFAULT="b6f77b65,16b78196,e12f9a14,221dfab4"

cd "$ROOT_DIR"

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

mkdir -p "$RUN_ROOT" "$MODEL_BASE" "$HF_CACHE_DIR"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; not preparing the numericchars checkpoint and not launching src.main."
  echo "source_model=$SOURCE_MODEL"
  echo "numeric_tokenizer_repo=$NUMERIC_TOKENIZER_REPO"
  echo "numeric_model_dir=$NUMERIC_MODEL_DIR"
  echo "default_probe_task_ids=$PROBE_TASK_IDS_DEFAULT"
  exit 0
fi

if [[ "${FORCE_PREPARE_NUMERIC_MODEL:-false}" =~ ^(1|true|yes|on)$ || ! -f "$NUMERIC_MODEL_DIR/config.json" || ! -f "$NUMERIC_MODEL_DIR/model.safetensors.index.json" ]]; then
  echo "[$(date -Is)] Preparing numericchars checkpoint for $SOURCE_MODEL"
  prepare_args=(
    "$ROOT_DIR/scripts/prepare_t5gemma2_numericchars_dropvision.py"
    --source-model "$SOURCE_MODEL"
    --numeric-tokenizer-repo "$NUMERIC_TOKENIZER_REPO"
    --output-dir "$NUMERIC_MODEL_DIR"
    --cache-dir "$HF_CACHE_DIR"
  )
  if [[ "${FORCE_PREPARE_NUMERIC_MODEL:-false}" =~ ^(1|true|yes|on)$ ]]; then
    prepare_args+=(--force)
  fi
  "$PYTHON_BIN" "${prepare_args[@]}" 2>&1 | tee "$RUN_ROOT/prepare_numericchars.log"
else
  echo "[$(date -Is)] Reusing numericchars checkpoint: $NUMERIC_MODEL_DIR"
fi

if [[ "${PREPARE_ONLY:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "PREPARE_ONLY=true; numericchars checkpoint preparation complete."
  exit 0
fi

if [[ "${WAIT_FOR_GPU_IDLE:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "[$(date -Is)] WAIT_FOR_GPU_IDLE=true; waiting for an empty CUDA compute process list."
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | rg -q '[0-9]'; do
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits || true
    sleep "${GPU_IDLE_POLL_SECONDS:-30}"
  done
fi

REQUESTED_TTT_ITEMS="${T5GEMMA_9B2B_TTT_ITEMS:-32}"
REQUESTED_INFERENCE_ITEMS="${T5GEMMA_9B2B_INFERENCE_ITEMS:-8}"

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-false}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
export WANDB_RUN_NAME="$WANDB_NAME"
export WANDB_TAGS="${WANDB_TAGS:-t5gemma-9b2b-ul2-it,numericchars,compat-probe,arc2}"
export WANDB_DIR="${WANDB_DIR:-$RUN_ROOT/wandb}"
mkdir -p "$WANDB_DIR"

export DATA_PATH="${DATA_PATH:-$ARC2_DATA}"
export ARC_DATA_PATH="$DATA_PATH"
export SOLUTIONS_PATH="${SOLUTIONS_PATH:-$ARC2_SOLUTIONS}"
export TEST_MODE=true
export DETECT_TEST_MODE_ID=false
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-$PROBE_TASK_IDS_DEFAULT}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-4}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TTT_ITEMS="$REQUESTED_TTT_ITEMS"
export TEST_MODE_INFERENCE_ITEMS="$REQUESTED_INFERENCE_ITEMS"
export GLOBAL_TTT_ENABLED=true
export SE="${SE:-1}"

export MODEL_CONFIG_MODULES=t5gemma_9b2b_ul2_it_numericchars_nvarc
export MODEL_PATHS="$NUMERIC_MODEL_DIR"
export T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH="$NUMERIC_MODEL_DIR"
export T5GEMMA_9B2B_FAST_BACKEND=transformers

export ARC_PRETRAINED_DIR="${ARC_PRETRAINED_DIR:-$MODEL_BASE/pretrained}"
export ARC_LOG_DIR="$RUN_ROOT/logs"
export ARC_TRAINING_LOG_DIR="$RUN_ROOT/training_logs"
export RELOAD_PATH="$RUN_ROOT/reload"

export PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-0}"
export PRETRAINING_STEPS="${PRETRAINING_STEPS:-0}"
export T5GEMMA_9B2B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
export T5GEMMA_9B2B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
export T5GEMMA_9B2B_NVARC_PRETRAIN_SUBDIR="${T5GEMMA_9B2B_NVARC_PRETRAIN_SUBDIR:-${RUN_NAME}_unused_pretrain_skip}"
export T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS="${T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS:-false}"

export T5GEMMA_9B2B_TTT_ENABLED=true
export T5GEMMA_9B2B_AIRV_ENABLED=true
export T5GEMMA_9B2B_TTT_ITEMS="$REQUESTED_TTT_ITEMS"
export T5GEMMA_9B2B_INFERENCE_ITEMS="$REQUESTED_INFERENCE_ITEMS"
export T5GEMMA_9B2B_TTT_SUPPORT_PAIR_MODE="${T5GEMMA_9B2B_TTT_SUPPORT_PAIR_MODE:-original}"
export T5GEMMA_9B2B_INFERENCE_SUPPORT_PAIR_MODE="${T5GEMMA_9B2B_INFERENCE_SUPPORT_PAIR_MODE:-original}"
export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS="${T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS:-true}"
export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS_FALLBACK="${T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS_FALLBACK:-none}"
export T5GEMMA_9B2B_TASK_GROUP_SIZE="${T5GEMMA_9B2B_TASK_GROUP_SIZE:-1}"
export T5GEMMA_9B2B_GROUP_ITEMIZED_TEST_ITEMS="${T5GEMMA_9B2B_GROUP_ITEMIZED_TEST_ITEMS:-true}"

export T5GEMMA_9B2B_MAX_INPUT_LENGTH="${T5GEMMA_9B2B_MAX_INPUT_LENGTH:-2048}"
export T5GEMMA_9B2B_MAX_TARGET_LENGTH="${T5GEMMA_9B2B_MAX_TARGET_LENGTH:-1024}"
export T5GEMMA_9B2B_MAX_GENERATION_LENGTH="${T5GEMMA_9B2B_MAX_GENERATION_LENGTH:-1024}"
export T5GEMMA_9B2B_LEFT_TRUNCATION="${T5GEMMA_9B2B_LEFT_TRUNCATION:-true}"
export T5GEMMA_9B2B_GENERATION_USE_CACHE="${T5GEMMA_9B2B_GENERATION_USE_CACHE:-true}"
export T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING="${T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING:-true}"
export T5GEMMA_9B2B_TRAIN_BATCH_SIZE="${T5GEMMA_9B2B_TRAIN_BATCH_SIZE:-1}"
export T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS="${T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS:-1}"
export T5GEMMA_9B2B_EVAL_BATCH_SIZE="${T5GEMMA_9B2B_EVAL_BATCH_SIZE:-1}"
export T5GEMMA_9B2B_LOAD_IN_4BIT="${T5GEMMA_9B2B_LOAD_IN_4BIT:-true}"
export T5GEMMA_9B2B_LEARNING_RATE="${T5GEMMA_9B2B_LEARNING_RATE:-5e-5}"
export T5GEMMA_9B2B_WEIGHT_DECAY="${T5GEMMA_9B2B_WEIGHT_DECAY:-0.01}"
export T5GEMMA_9B2B_WARMUP_RATIO="${T5GEMMA_9B2B_WARMUP_RATIO:-0.03}"
export T5GEMMA_9B2B_LORA_R="${T5GEMMA_9B2B_LORA_R:-8}"
export T5GEMMA_9B2B_LORA_ALPHA="${T5GEMMA_9B2B_LORA_ALPHA:-16}"
export T5GEMMA_9B2B_LORA_DROPOUT="${T5GEMMA_9B2B_LORA_DROPOUT:-0.1}"
export T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD="${T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD:-false}"
export T5GEMMA_9B2B_LORA_MODULES_TO_SAVE="${T5GEMMA_9B2B_LORA_MODULES_TO_SAVE:-}"
export T5GEMMA_9B2B_SAVE_STEPS="${T5GEMMA_9B2B_SAVE_STEPS:-1000}"
export T5GEMMA_9B2B_SAVE_ADAPTER_ONLY=true
export T5GEMMA_9B2B_SAVE_OPTIMIZER=false
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-1}"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-6}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-10}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
run_name=$RUN_NAME
source_model=$SOURCE_MODEL
numeric_tokenizer_repo=$NUMERIC_TOKENIZER_REPO
numeric_model_dir=$NUMERIC_MODEL_DIR
data_path=$DATA_PATH
solutions_path=$SOLUTIONS_PATH
test_mode_task_ids=$TEST_MODE_TASK_IDS
probe_task_notes=b6f77b65 has 3 test items; 16b78196 is the ARC2 holdout largest prompt proxy; e12f9a14 is the largest output proxy; 221dfab4 adds another large two-item task.
pretraining_examples=$PRETRAINING_EXAMPLES
pretraining_steps=$PRETRAINING_STEPS
ttt_items=$T5GEMMA_9B2B_TTT_ITEMS
inference_items=$T5GEMMA_9B2B_INFERENCE_ITEMS
max_input_length=$T5GEMMA_9B2B_MAX_INPUT_LENGTH
train_batch_size=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$T5GEMMA_9B2B_EVAL_BATCH_SIZE
load_in_4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT
gradient_checkpointing=$T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING
generation_use_cache=$T5GEMMA_9B2B_GENERATION_USE_CACHE
lora_r=$T5GEMMA_9B2B_LORA_R
modules_to_save=$T5GEMMA_9B2B_LORA_MODULES_TO_SAVE
notes=Compatibility probe for google/t5gemma-9b-2b-ul2-it using the local numericchars tokenizer conversion path.
EOF

echo "======================================================================"
echo "[$(date -Is)] T5Gemma 9B/2B UL2-IT numericchars compatibility probe"
echo "run_root=$RUN_ROOT"
echo "source_model=$SOURCE_MODEL"
echo "numeric_model_dir=$NUMERIC_MODEL_DIR"
echo "task_ids=$TEST_MODE_TASK_IDS"
echo "settings: pretrain=$PRETRAINING_STEPS ttt=$T5GEMMA_9B2B_TTT_ITEMS inf=$T5GEMMA_9B2B_INFERENCE_ITEMS input=$T5GEMMA_9B2B_MAX_INPUT_LENGTH bs=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE ga=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS eval_bs=$T5GEMMA_9B2B_EVAL_BATCH_SIZE 4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT grad_ckpt=$T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING cache=$T5GEMMA_9B2B_GENERATION_USE_CACHE"
echo "======================================================================"

set +e
"$PYTHON_BIN" -m src.main 2>&1 | tee "$RUN_ROOT/run.log"
status=${PIPESTATUS[0]}
set -e

echo "[$(date -Is)] T5Gemma 9B/2B UL2-IT numericchars compatibility probe finished with status=$status"
exit "$status"
