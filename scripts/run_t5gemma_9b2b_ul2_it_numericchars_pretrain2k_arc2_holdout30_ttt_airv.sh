#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-t5gemma_9b2b_ul2_it_numericchars_pretrain2k_arc2_holdout30_ttt256_airv50_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/$RUN_NAME}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/8T/arc2026-models/t5gemma}"
PRETRAINED_BASE="${PRETRAINED_BASE:-/media/jcole75/8T/arc2026-models/pretrained}"
SOURCE_MODEL="${SOURCE_MODEL:-google/t5gemma-9b-2b-ul2-it}"
NUMERIC_TOKENIZER_REPO="${NUMERIC_TOKENIZER_REPO:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
TOKENIZER_MODE="${T5GEMMA_9B2B_TOKENIZER_MODE:-${TOKENIZER_MODE:-repo_numericchars}}"
PRESERVED_UNUSED_COUNT="${T5GEMMA_9B2B_PRESERVED_UNUSED_COUNT:-${PRESERVED_UNUSED_COUNT:-100}}"
PRESERVED_LOWERCASE_TOKENS="${T5GEMMA_9B2B_PRESERVED_LOWERCASE_TOKENS:-${PRESERVED_LOWERCASE_TOKENS:-abcdefghij}}"
PRESERVED_MODEL_MAX_LENGTH="${T5GEMMA_9B2B_MODEL_MAX_LENGTH:-${T5GEMMA_9B2B_MAX_INPUT_LENGTH:-8192}}"
if [[ -z "${NUMERIC_MODEL_DIR:-}" ]]; then
  if [[ "$TOKENIZER_MODE" == "preserve_ul2_numericchars" ]]; then
    NUMERIC_MODEL_DIR="$MODEL_BASE/t5gemma-9b-2b-ul2-it-numericchars-ul2preserved"
  else
    NUMERIC_MODEL_DIR="$MODEL_BASE/t5gemma-9b-2b-ul2-it-numericchars"
  fi
fi
PRETRAIN_SUBDIR="${PRETRAIN_SUBDIR:-${RUN_NAME}_pretrained}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/media/jcole75/8T/hf_cache}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
HOLDOUT_IDS_FILE="${HOLDOUT_IDS_FILE:-$HOLDOUT_DIR/holdout_ids.txt}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"
BATCH_PROBE_LOG="${BATCH_PROBE_LOG:-/tmp/t5gemma_9b2b_batch_probe_high.log}"

cd "$ROOT_DIR"

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

if [[ ! -s "$HOLDOUT_IDS_FILE" ]]; then
  echo "Missing holdout ids file: $HOLDOUT_IDS_FILE" >&2
  exit 1
fi
HOLDOUT_IDS="$(paste -sd, "$HOLDOUT_IDS_FILE")"

mkdir -p "$RUN_ROOT" "$MODEL_BASE" "$PRETRAINED_BASE" "$HF_CACHE_DIR"
if [[ -s "$BATCH_PROBE_LOG" ]]; then
  cp "$BATCH_PROBE_LOG" "$RUN_ROOT/batch_probe_high.log"
fi

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

if [[ "${FORCE_PREPARE_NUMERIC_MODEL:-false}" =~ ^(1|true|yes|on)$ || ! -f "$NUMERIC_MODEL_DIR/config.json" || ! -f "$NUMERIC_MODEL_DIR/model.safetensors.index.json" ]]; then
  echo "[$(date -Is)] Preparing numericchars checkpoint for $SOURCE_MODEL"
  prepare_args=(
    "$ROOT_DIR/scripts/prepare_t5gemma2_numericchars_dropvision.py"
    --source-model "$SOURCE_MODEL"
    --numeric-tokenizer-repo "$NUMERIC_TOKENIZER_REPO"
    --tokenizer-mode "$TOKENIZER_MODE"
    --preserved-unused-count "$PRESERVED_UNUSED_COUNT"
    --preserved-lowercase-tokens "$PRESERVED_LOWERCASE_TOKENS"
    --model-max-length "$PRESERVED_MODEL_MAX_LENGTH"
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

REQUESTED_TTT_ITEMS="${T5GEMMA_9B2B_TTT_ITEMS:-256}"
REQUESTED_INFERENCE_ITEMS="${T5GEMMA_9B2B_INFERENCE_ITEMS:-50}"
TRAIN_BATCH_SIZE_DEFAULT="${T5GEMMA_9B2B_TRAIN_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_DEFAULT="${T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS:-1}"
PRETRAIN_EXAMPLES_SEEN_TARGET="${PRETRAIN_EXAMPLES_SEEN_TARGET:-2000}"
PRETRAIN_EFFECTIVE_BATCH=$((TRAIN_BATCH_SIZE_DEFAULT * GRADIENT_ACCUMULATION_DEFAULT))
if (( PRETRAIN_EFFECTIVE_BATCH < 1 )); then
  echo "Invalid effective pretrain batch: train_batch=$TRAIN_BATCH_SIZE_DEFAULT ga=$GRADIENT_ACCUMULATION_DEFAULT" >&2
  exit 1
fi
PRETRAIN_STEPS_DEFAULT=$(((PRETRAIN_EXAMPLES_SEEN_TARGET + PRETRAIN_EFFECTIVE_BATCH - 1) / PRETRAIN_EFFECTIVE_BATCH))

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma9b2b}"
export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
export WANDB_RUN_NAME="$WANDB_NAME"
export WANDB_TAGS="${WANDB_TAGS:-t5gemma-9b2b-ul2-it,numericchars,arc2-holdout30,pretrain2k,ttt256,airv50,cache}"
export WANDB_DIR="${WANDB_DIR:-$RUN_ROOT/wandb}"
EXPERIMENT_NOTES="${EXPERIMENT_NOTES:-ARC2 holdout30 T5Gemma 9B-2B UL2-IT numericchars run. Batch probe: train4 peak 11.79GB, eval16 peak 12.10GB with KV cache, context 2048/1024. Full Trainer OOMed at train8, so train4 is the production default.}"
mkdir -p "$WANDB_DIR"

export DATA_PATH="${DATA_PATH:-$ARC2_DATA}"
export ARC_DATA_PATH="$DATA_PATH"
export SOLUTIONS_PATH="${SOLUTIONS_PATH:-$ARC2_SOLUTIONS}"
export TEST_MODE=true
export DETECT_TEST_MODE_ID=false
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-$HOLDOUT_IDS}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-30}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TTT_ITEMS="$REQUESTED_TTT_ITEMS"
export TEST_MODE_INFERENCE_ITEMS="$REQUESTED_INFERENCE_ITEMS"
export GLOBAL_TTT_ENABLED=true
export SE="${SE:-1}"

export MODEL_CONFIG_MODULES=t5gemma_9b2b_ul2_it_numericchars_nvarc
export MODEL_PATHS="$NUMERIC_MODEL_DIR"
export T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH="$NUMERIC_MODEL_DIR"
export T5GEMMA_9B2B_FAST_BACKEND=transformers

export ARC_PRETRAINED_DIR="$PRETRAINED_BASE"
export ARC_LOG_DIR="$RUN_ROOT/logs"
export ARC_TRAINING_LOG_DIR="$RUN_ROOT/training_logs"
export RELOAD_PATH="$RUN_ROOT/reload"

export PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-$PRETRAIN_EXAMPLES_SEEN_TARGET}"
export PRETRAINING_STEPS="${PRETRAINING_STEPS:-$PRETRAIN_STEPS_DEFAULT}"
export T5GEMMA_9B2B_NVARC_PRETRAIN_EXAMPLES="$PRETRAINING_EXAMPLES"
export T5GEMMA_9B2B_NVARC_PRETRAIN_STEPS="$PRETRAINING_STEPS"
export T5GEMMA_9B2B_NVARC_PRETRAIN_SUBDIR="$PRETRAIN_SUBDIR"
export T5GEMMA_9B2B_NVARC_HF_DATASET="${T5GEMMA_9B2B_NVARC_HF_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}"
export T5GEMMA_9B2B_NVARC_HF_SHUFFLE_BUFFER="${T5GEMMA_9B2B_NVARC_HF_SHUFFLE_BUFFER:-4096}"
export T5GEMMA_9B2B_NVARC_PRETRAIN_SEED="${T5GEMMA_9B2B_NVARC_PRETRAIN_SEED:-42}"
export T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS="${T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS:-true}"

export T5GEMMA_9B2B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=original
export T5GEMMA_9B2B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
export T5GEMMA_9B2B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=1
export T5GEMMA_9B2B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=last
export T5GEMMA_9B2B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=1
export T5GEMMA_9B2B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER=false

export T5GEMMA_9B2B_TTT_ENABLED=true
export T5GEMMA_9B2B_AIRV_ENABLED=true
export T5GEMMA_9B2B_TTT_ITEMS="$REQUESTED_TTT_ITEMS"
export T5GEMMA_9B2B_INFERENCE_ITEMS="$REQUESTED_INFERENCE_ITEMS"
export T5GEMMA_9B2B_TTT_SUPPORT_PAIR_MODE=original
export T5GEMMA_9B2B_INFERENCE_SUPPORT_PAIR_MODE=original
export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS=true
export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
export T5GEMMA_9B2B_TASK_GROUP_SIZE=1
export T5GEMMA_9B2B_GROUP_ITEMIZED_TEST_ITEMS=true

export T5GEMMA_9B2B_MAX_INPUT_LENGTH="${T5GEMMA_9B2B_MAX_INPUT_LENGTH:-2048}"
export T5GEMMA_9B2B_MAX_TARGET_LENGTH="${T5GEMMA_9B2B_MAX_TARGET_LENGTH:-1024}"
export T5GEMMA_9B2B_MAX_GENERATION_LENGTH="${T5GEMMA_9B2B_MAX_GENERATION_LENGTH:-1024}"
export T5GEMMA_9B2B_LEFT_TRUNCATION="${T5GEMMA_9B2B_LEFT_TRUNCATION:-true}"
export T5GEMMA_9B2B_GENERATION_USE_CACHE="${T5GEMMA_9B2B_GENERATION_USE_CACHE:-true}"
export T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING="${T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING:-true}"
export T5GEMMA_9B2B_TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE_DEFAULT"
export T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS="$GRADIENT_ACCUMULATION_DEFAULT"
export T5GEMMA_9B2B_EVAL_BATCH_SIZE="${T5GEMMA_9B2B_EVAL_BATCH_SIZE:-16}"
export T5GEMMA_9B2B_LOAD_IN_4BIT="${T5GEMMA_9B2B_LOAD_IN_4BIT:-true}"
export T5GEMMA_9B2B_LEARNING_RATE="${T5GEMMA_9B2B_LEARNING_RATE:-5e-5}"
export T5GEMMA_9B2B_WEIGHT_DECAY="${T5GEMMA_9B2B_WEIGHT_DECAY:-0.01}"
export T5GEMMA_9B2B_WARMUP_RATIO="${T5GEMMA_9B2B_WARMUP_RATIO:-0.03}"
export T5GEMMA_9B2B_LORA_R="${T5GEMMA_9B2B_LORA_R:-16}"
export T5GEMMA_9B2B_LORA_ALPHA="${T5GEMMA_9B2B_LORA_ALPHA:-32}"
export T5GEMMA_9B2B_LORA_DROPOUT="${T5GEMMA_9B2B_LORA_DROPOUT:-0.1}"
export T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD="${T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD:-false}"
export T5GEMMA_9B2B_LORA_MODULES_TO_SAVE="${T5GEMMA_9B2B_LORA_MODULES_TO_SAVE:-}"
export T5GEMMA_9B2B_SAVE_STEPS="${T5GEMMA_9B2B_SAVE_STEPS:-1000}"
export T5GEMMA_9B2B_SAVE_ADAPTER_ONLY=true
export T5GEMMA_9B2B_SAVE_OPTIMIZER=false
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-30}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
run_name=$RUN_NAME
source_model=$SOURCE_MODEL
numeric_tokenizer_repo=$NUMERIC_TOKENIZER_REPO
tokenizer_mode=$TOKENIZER_MODE
preserved_unused_count=$PRESERVED_UNUSED_COUNT
preserved_lowercase_tokens=$PRESERVED_LOWERCASE_TOKENS
preserved_model_max_length=$PRESERVED_MODEL_MAX_LENGTH
numeric_model_dir=$NUMERIC_MODEL_DIR
pretrain_checkpoint=$PRETRAINED_BASE/$PRETRAIN_SUBDIR
data_path=$DATA_PATH
solutions_path=$SOLUTIONS_PATH
test_mode_task_ids=$TEST_MODE_TASK_IDS
pretraining_examples_limit=$PRETRAINING_EXAMPLES
pretraining_examples_seen_target=$PRETRAIN_EXAMPLES_SEEN_TARGET
pretraining_effective_batch=$PRETRAIN_EFFECTIVE_BATCH
pretraining_steps=$PRETRAINING_STEPS
ttt_items=$T5GEMMA_9B2B_TTT_ITEMS
inference_items=$T5GEMMA_9B2B_INFERENCE_ITEMS
max_input_length=$T5GEMMA_9B2B_MAX_INPUT_LENGTH
max_target_length=$T5GEMMA_9B2B_MAX_TARGET_LENGTH
max_generation_length=$T5GEMMA_9B2B_MAX_GENERATION_LENGTH
generation_use_cache=$T5GEMMA_9B2B_GENERATION_USE_CACHE
train_batch_size=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$T5GEMMA_9B2B_EVAL_BATCH_SIZE
load_in_4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT
gradient_checkpointing=$T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING
lora_r=$T5GEMMA_9B2B_LORA_R
lora_alpha=$T5GEMMA_9B2B_LORA_ALPHA
modules_to_save=$T5GEMMA_9B2B_LORA_MODULES_TO_SAVE
batch_probe=train4 peak 11.79GB; train8 standalone peak 17.95GB but full Trainer OOMed; eval16 peak 12.10GB; input 2048; target/generation 1024; generation use_cache true
notes=$EXPERIMENT_NOTES
EOF

echo "======================================================================"
echo "[$(date -Is)] T5Gemma 9B/2B UL2-IT numericchars ARC2 holdout30"
echo "run_root=$RUN_ROOT"
echo "source_model=$SOURCE_MODEL"
echo "numeric_model_dir=$NUMERIC_MODEL_DIR"
echo "checkpoint=$PRETRAINED_BASE/$PRETRAIN_SUBDIR"
echo "task_ids=$TEST_MODE_TASK_IDS"
echo "settings: pretrain_steps=$PRETRAINING_STEPS target_seen=$PRETRAIN_EXAMPLES_SEEN_TARGET ttt=$T5GEMMA_9B2B_TTT_ITEMS inf=$T5GEMMA_9B2B_INFERENCE_ITEMS input=$T5GEMMA_9B2B_MAX_INPUT_LENGTH target=$T5GEMMA_9B2B_MAX_TARGET_LENGTH gen=$T5GEMMA_9B2B_MAX_GENERATION_LENGTH bs=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE ga=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS eval_bs=$T5GEMMA_9B2B_EVAL_BATCH_SIZE cache=$T5GEMMA_9B2B_GENERATION_USE_CACHE 4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT"
echo "======================================================================"

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; not launching src.main."
  exit 0
fi

set +e
"$PYTHON_BIN" -m src.main 2>&1 | tee "$RUN_ROOT/run.log"
status=${PIPESTATUS[0]}
set -e

echo "[$(date -Is)] T5Gemma 9B/2B UL2-IT numericchars run finished with status=$status"
exit "$status"
