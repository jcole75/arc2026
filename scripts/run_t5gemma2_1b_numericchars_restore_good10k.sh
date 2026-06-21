#!/usr/bin/env bash
set -euo pipefail

# Reproduce the known-good 10k T5Gemma2 numericchars pretraining recipe.
#
# Source checkpoint used to reconstruct this:
#   /media/jcole75/Acer/arc2026-models/pretrained/
#   t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k
#
# Checkpoint-proven settings:
#   examples=50k, steps=10k, context=2048, train_batch=2, grad_acc=1,
#   gradient_checkpointing=false, support_pair_mode=original,
#   holdouts_per_row=1, holdout_strategy=last, support_reorders=1,
#   LoRA-only modules_to_save=null.

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/Acer/arc2026-models/pretrained}"
STAMP="${STAMP:-$(date +%Y%m%d_t5gemma1b_restore_good10k)}"

BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
PRETRAIN_SUBDIR="${PRETRAIN_SUBDIR:-t5gemma2_1b_numericchars_nvarc_v2_${STAMP}}"
PRETRAIN_RUN_ROOT="${PRETRAIN_RUN_ROOT:-$RUN_BASE/${STAMP}_pretrain}"
CHECKPOINT="$MODEL_BASE/$PRETRAIN_SUBDIR"

cd "$ROOT_DIR"
mkdir -p "$PRETRAIN_RUN_ROOT" "$MODEL_BASE"

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
elif [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

cat > "$PRETRAIN_RUN_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
phase=restore_good10k_pretraining
base_model=$BASE_MODEL
checkpoint=$CHECKPOINT
dataset=mindware/nvarc-augmented-rebuilt-v2-balanced
pretraining_examples=50000
pretraining_steps=10000
support_pair_mode=original
max_support_pairs=-1
holdouts_per_row=1
holdout_strategy=last
support_reorders_per_holdout=1
preserve_record_order=false
max_input_length=2048
max_target_length=1024
left_truncation=true
train_batch_size=2
gradient_accumulation_steps=1
gradient_checkpointing=false
learning_rate=5e-5
weight_decay=0.01
warmup_ratio=0.03
save_steps=1000
lora_r=16
lora_alpha=32
lora_dropout=0.1
lora_modules_to_save=
notes=Pinned reproduction of the 20260611 good 10k checkpoint recipe from saved training_args.bin and pretraining_metrics.json.
EOF

echo "======================================================================"
echo "[$(date -Is)] Restore good 10k T5Gemma2 numericchars pretraining"
echo "run_root=$PRETRAIN_RUN_ROOT"
echo "base_model=$BASE_MODEL"
echo "checkpoint=$CHECKPOINT"
echo "======================================================================"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-0}"
export ARC_DISABLE_UNSLOTH_IMPORT=1
export T5GEMMA2_1B_FAST_BACKEND=transformers
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma}"
export WANDB_NAME="${WANDB_NAME:-restore-good10k-$STAMP}"
export WANDB_TAGS="${WANDB_TAGS:-t5gemma2-1b,numericchars,restore-good10k,nvarc,arc15}"
export WANDB_DIR="${WANDB_DIR:-$PRETRAIN_RUN_ROOT/wandb}"
export WANDB_NOTES="${WANDB_NOTES:-Pinned reproduction of the good 20260611 T5Gemma2 numericchars 10k checkpoint.}"
mkdir -p "$WANDB_DIR"
if [[ "$ARC_ENABLE_WANDB" =~ ^(1|true|yes|on)$ && -z "${WANDB_API_KEY:-}" ]]; then
  echo "ERROR: ARC_ENABLE_WANDB=true but WANDB_API_KEY is not set. Set WANDB_API_KEY or ARC_ENABLE_WANDB=false." >&2
  exit 1
fi

export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_challenges.json}"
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
export ARC_LOG_DIR="$PRETRAIN_RUN_ROOT/logs"
export ARC_TRAINING_LOG_DIR="$PRETRAIN_RUN_ROOT/training_logs"
export RELOAD_PATH="$PRETRAIN_RUN_ROOT/reload"

export PRETRAINING_EXAMPLES=50000
export PRETRAINING_STEPS=10000
export PRETRAINING_VERBOSE="${PRETRAINING_VERBOSE:-1}"
export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES=50000
export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS=10000
export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$PRETRAIN_SUBDIR"
export T5GEMMA2_1B_NVARC_HF_DATASET=mindware/nvarc-augmented-rebuilt-v2-balanced
export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER=4096
export T5GEMMA2_1B_NVARC_PRETRAIN_SEED=42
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
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-24}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

echo "Pinned settings:"
echo "  examples=$PRETRAINING_EXAMPLES steps=$PRETRAINING_STEPS"
echo "  max_input=$T5GEMMA2_1B_MAX_INPUT_LENGTH batch=$T5GEMMA2_1B_TRAIN_BATCH_SIZE grad_acc=$T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS"
echo "  gradient_checkpointing=$T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING modules_to_save='${T5GEMMA2_1B_LORA_MODULES_TO_SAVE}'"
echo "  support=$T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE holdouts=$T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW strategy=$T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY reorders=$T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT"
echo "  wandb_enabled=$ARC_ENABLE_WANDB project=$WANDB_PROJECT mode=$WANDB_MODE name=$WANDB_NAME"

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; not launching src.main."
  exit 0
fi

set +e
"$PYTHON_BIN" -m src.main 2>&1 | tee "$PRETRAIN_RUN_ROOT/pretrain.log"
status=${PIPESTATUS[0]}
set -e

echo "[$(date -Is)] Restore good 10k run finished with status=$status"
exit "$status"
