#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
MODEL_BASE="${MODEL_BASE:-/media/jcole75/Acer/arc2026-models/pretrained}"
STAMP="${STAMP:-20260615_t5gemma1b_goodpath_1k_grid_wandb}"
BASE_MODEL="${BASE_MODEL:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"

GRID_PRETRAINING_EXAMPLES="${GRID_PRETRAINING_EXAMPLES:-${PRETRAINING_EXAMPLES:-50000}}"
GRID_PRETRAINING_STEPS="${GRID_PRETRAINING_STEPS:-${PRETRAINING_STEPS:-1000}}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"

EVAL_NUM_TASKS="${EVAL_NUM_TASKS:-10}"
EVAL_SAMPLE_SEED="${EVAL_SAMPLE_SEED:-42}"
EVAL_TTT_ITEMS="${EVAL_TTT_ITEMS:-500}"
EVAL_INFERENCE_ITEMS="${EVAL_INFERENCE_ITEMS:-50}"
EVAL_SUPPORT_MODE="${EVAL_SUPPORT_MODE:-original}"
EVAL_TASK_GROUP_SIZE="${EVAL_TASK_GROUP_SIZE:-1}"
EVAL_TRAIN_BATCH_SIZE="${EVAL_TRAIN_BATCH_SIZE:-2}"
EVAL_GRAD_ACC="${EVAL_GRAD_ACC:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-20}"

FULL_FT_SMOKE_STEPS="${FULL_FT_SMOKE_STEPS:-20}"
FULL_FT_SMOKE_EXAMPLES="${FULL_FT_SMOKE_EXAMPLES:-200}"
RUN_FULL_FT_1K_IF_SMOKE_OK="${RUN_FULL_FT_1K_IF_SMOKE_OK:-true}"

GRID_ROOT="$RUN_BASE/$STAMP"

cd "$ROOT_DIR"
mkdir -p "$GRID_ROOT" "$MODEL_BASE"

if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping $ROOT_DIR/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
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
export T5GEMMA2_1B_FAST_BACKEND=transformers
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,roundup_power2_divisions:[32:256,64:128,256:64,>:32]}"

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma-grid}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$STAMP}"
export WANDB_GROUP="${WANDB_GROUP:-$STAMP}"
export WANDB_TAGS="${WANDB_TAGS:-t5gemma2-1b,numericchars,goodpath-grid,arc15,nvarc}"
if [[ "$ARC_ENABLE_WANDB" =~ ^(1|true|yes|on)$ && -z "${WANDB_API_KEY:-}" ]]; then
  echo "ERROR: ARC_ENABLE_WANDB=true but WANDB_API_KEY is not set." >&2
  exit 1
fi

cat > "$GRID_ROOT/experiment_manifest.txt" <<EOF
stamp=$STAMP
base_model=$BASE_MODEL
pretraining_examples=$GRID_PRETRAINING_EXAMPLES
pretraining_steps=$GRID_PRETRAINING_STEPS
learning_rate=$LEARNING_RATE
eval_num_tasks=$EVAL_NUM_TASKS
eval_sample_seed=$EVAL_SAMPLE_SEED
eval_ttt_items=$EVAL_TTT_ITEMS
eval_inference_items=$EVAL_INFERENCE_ITEMS
eval_support_mode=$EVAL_SUPPORT_MODE
eval_task_group_size=$EVAL_TASK_GROUP_SIZE
wandb_project=$WANDB_PROJECT
wandb_group=$WANDB_RUN_GROUP
conditions=full_ft_good_1k_if_smoke_ok,good_lora_1k,good_embedhead_1k,badpath_original_1k
notes=All main conditions use the same HF record count and 1k optimizer steps. Good path is the checkpoint-proven 2048/original/batch2/no-gradient-checkpointing/LoRA-only recipe. Badpath keeps original support encoding but uses newer/broken-path mechanics: 4096 context, gradient checkpointing, all holdouts, support reorders, record order preservation, grouped batches.
EOF

has_model_weights() {
  local path="$1"
  find "$path" -maxdepth 2 \( \
    -name 'adapter_model.safetensors' -o \
    -name 'adapter_model.bin' -o \
    -name 'model.safetensors' -o \
    -name 'pytorch_model.bin' \
  \) | grep -q .
}

common_pretrain_env() {
  local condition="$1"
  local run_root="$2"
  local subdir="$3"
  local examples="$4"
  local steps="$5"
  local wandb_job_type="$6"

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
  export T5GEMMA2_1B_TTT_ITEMS=0
  export T5GEMMA2_1B_INFERENCE_ITEMS=0

  export ARC_PRETRAINED_DIR="$MODEL_BASE"
  export ARC_LOG_DIR="$run_root/logs"
  export ARC_TRAINING_LOG_DIR="$run_root/training_logs"
  export RELOAD_PATH="$run_root/reload"

  export PRETRAINING_EXAMPLES="$examples"
  export PRETRAINING_STEPS="$steps"
  export PRETRAINING_VERBOSE="${PRETRAINING_VERBOSE:-1}"
  export T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES="$examples"
  export T5GEMMA2_1B_NVARC_PRETRAIN_STEPS="$steps"
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="$subdir"
  export T5GEMMA2_1B_NVARC_HF_DATASET=mindware/nvarc-augmented-rebuilt-v2-balanced
  export T5GEMMA2_1B_NVARC_HF_SHUFFLE_BUFFER=4096
  export T5GEMMA2_1B_NVARC_PRETRAIN_SEED=42
  export T5GEMMA2_1B_REQUIRE_PRETRAINING_SUCCESS=true
  export T5GEMMA2_1B_LEARNING_RATE="$LEARNING_RATE"
  export T5GEMMA2_1B_WEIGHT_DECAY=0.01
  export T5GEMMA2_1B_WARMUP_RATIO=0.03
  export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA2_1B_MAX_GENERATION_LENGTH="$MAX_TARGET_LENGTH"
  export T5GEMMA2_1B_LEFT_TRUNCATION=true
  export T5GEMMA2_1B_SAVE_STEPS="$steps"
  export T5GEMMA2_1B_SAVE_OPTIMIZER=false
  export SAVE_TOTAL_LIMIT=2
  export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-24}"
  export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"

  export WANDB_NAME="${condition}-${wandb_job_type}-${STAMP}"
  export WANDB_RUN_NAME="$WANDB_NAME"
  export WANDB_JOB_TYPE="$wandb_job_type"
  export WANDB_DIR="$run_root/wandb"
  export WANDB_NOTES="T5Gemma2 numericchars ${condition} ${wandb_job_type}; group=$WANDB_RUN_GROUP"
  mkdir -p "$WANDB_DIR"
}

set_good_path_env() {
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=last
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=1
  export T5GEMMA2_1B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER=false
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=false
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=false
  export T5GEMMA2_1B_MAX_INPUT_LENGTH=2048
}

set_badpath_same_encoding_env() {
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE=original
  export T5GEMMA2_1B_NVARC_PRETRAIN_MAX_SUPPORT_PAIRS=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW=-1
  export T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY=all
  export T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT=8
  export T5GEMMA2_1B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER=true
  export T5GEMMA2_1B_GROUP_TTT_BATCHES=true
  export T5GEMMA2_1B_GROUP_CHUNKS_ADJACENT=true
  export T5GEMMA2_1B_MAX_INPUT_LENGTH=4096
}

set_lora_env() {
  local train_embed_head="$1"
  export T5GEMMA2_1B_LORA_ENABLED=true
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=true
  export T5GEMMA2_1B_LORA_R=16
  export T5GEMMA2_1B_LORA_ALPHA=32
  export T5GEMMA2_1B_LORA_DROPOUT=0.1
  if [[ "$train_embed_head" =~ ^(1|true|yes|on)$ ]]; then
    export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=true
    export T5GEMMA2_1B_LORA_MODULES_TO_SAVE=embed_tokens,lm_head
  else
    export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=false
    export T5GEMMA2_1B_LORA_MODULES_TO_SAVE=
  fi
}

set_full_ft_env() {
  export T5GEMMA2_1B_LORA_ENABLED=false
  export T5GEMMA2_1B_SAVE_ADAPTER_ONLY=false
  export T5GEMMA2_1B_TRAIN_EMBEDDINGS_AND_LM_HEAD=false
  export T5GEMMA2_1B_LORA_MODULES_TO_SAVE=
}

run_pretrain() {
  local condition="$1"
  local subdir="$2"
  local examples="$3"
  local steps="$4"
  local log_name="$5"
  local run_root="$GRID_ROOT/$condition/pretrain"
  local checkpoint="$MODEL_BASE/$subdir"
  mkdir -p "$run_root"

  cat > "$run_root/condition_manifest.txt" <<EOF
condition=$condition
subdir=$subdir
checkpoint=$checkpoint
examples=$examples
steps=$steps
max_input_length=${T5GEMMA2_1B_MAX_INPUT_LENGTH:-}
batch=${T5GEMMA2_1B_TRAIN_BATCH_SIZE:-}
grad_acc=${T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS:-}
gradient_checkpointing=${T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING:-}
lora_enabled=${T5GEMMA2_1B_LORA_ENABLED:-}
lora_modules_to_save=${T5GEMMA2_1B_LORA_MODULES_TO_SAVE:-}
support_pair_mode=${T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_PAIR_MODE:-}
holdouts_per_row=${T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUTS_PER_ROW:-}
holdout_strategy=${T5GEMMA2_1B_NVARC_PRETRAIN_HOLDOUT_STRATEGY:-}
support_reorders=${T5GEMMA2_1B_NVARC_PRETRAIN_SUPPORT_REORDERS_PER_HOLDOUT:-}
preserve_record_order=${T5GEMMA2_1B_NVARC_PRETRAIN_PRESERVE_RECORD_ORDER:-}
wandb_project=$WANDB_PROJECT
wandb_group=$WANDB_RUN_GROUP
wandb_name=$WANDB_NAME
EOF

  echo "======================================================================"
  echo "[$(date -Is)] Pretrain condition=$condition checkpoint=$checkpoint"
  echo "steps=$steps examples=$examples batch=${T5GEMMA2_1B_TRAIN_BATCH_SIZE:-} grad_acc=${T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS:-} max_input=${T5GEMMA2_1B_MAX_INPUT_LENGTH:-}"
  echo "lora=${T5GEMMA2_1B_LORA_ENABLED:-} modules_to_save='${T5GEMMA2_1B_LORA_MODULES_TO_SAVE:-}' wandb=$WANDB_NAME"
  echo "======================================================================"
  set +e
  "$PYTHON_BIN" -m src.main 2>&1 | tee "$run_root/$log_name"
  local status=${PIPESTATUS[0]}
  set -e
  echo "[$(date -Is)] Pretrain condition=$condition status=$status" | tee -a "$run_root/status.txt"
  return "$status"
}

run_eval() {
  local condition="$1"
  local checkpoint="$2"
  if [[ ! -d "$checkpoint" ]] || ! has_model_weights "$checkpoint"; then
    echo "[$(date -Is)] Skipping eval for $condition; checkpoint has no model weights: $checkpoint"
    return 0
  fi

  local eval_root="$GRID_ROOT/$condition/eval"
  mkdir -p "$eval_root"
  echo "======================================================================"
  echo "[$(date -Is)] Eval condition=$condition checkpoint=$checkpoint"
  echo "tasks=$EVAL_NUM_TASKS ttt=$EVAL_TTT_ITEMS inf=$EVAL_INFERENCE_ITEMS support=$EVAL_SUPPORT_MODE"
  echo "======================================================================"
  (
    export RUN_ROOT="$eval_root"
    export T5GEMMA2_1B_SUPPORT_STAMP="${STAMP}_${condition}_eval"
    export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$checkpoint"
    export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$EVAL_SUPPORT_MODE"
    export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$EVAL_SUPPORT_MODE"
    export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$EVAL_TRAIN_BATCH_SIZE"
    export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS="$EVAL_GRAD_ACC"
    export T5GEMMA2_1B_TASK_GROUP_SIZE="$EVAL_TASK_GROUP_SIZE"
    export T5GEMMA2_1B_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
    export T5GEMMA2_1B_USE_DYNAMIC_BATCHING=false
    export T5GEMMA2_1B_MAX_INPUT_LENGTH=2048
    export T5GEMMA2_1B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
    export T5GEMMA2_1B_MAX_GENERATION_LENGTH="$MAX_TARGET_LENGTH"
    export T5GEMMA2_1B_LEFT_TRUNCATION=true
    export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS=true
    export T5GEMMA2_1B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
    export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
    export TEST_MODE_NUM_TASKS="$EVAL_NUM_TASKS"
    export TEST_MODE_SAMPLE_SEED="$EVAL_SAMPLE_SEED"
    export T5GEMMA2_1B_GRID_TTT_ITEMS="$EVAL_TTT_ITEMS"
    export T5GEMMA2_1B_GRID_INFERENCE_ITEMS="$EVAL_INFERENCE_ITEMS"
    export ARC_DISABLE_TQDM="${ARC_DISABLE_TQDM:-0}"
    export ARC_ENABLE_WANDB=true
    export WANDB_MODE=online
    export WANDB_PROJECT="$WANDB_PROJECT"
    export WANDB_RUN_GROUP="$WANDB_RUN_GROUP"
    export WANDB_GROUP="$WANDB_GROUP"
    export WANDB_JOB_TYPE=eval-ttt-airv
    export WANDB_NAME="${condition}-eval-${STAMP}"
    export WANDB_RUN_NAME="$WANDB_NAME"
    export WANDB_DIR="$eval_root/wandb"
    export WANDB_NOTES="T5Gemma2 numericchars eval for $condition; group=$WANDB_RUN_GROUP"
    mkdir -p "$WANDB_DIR"
    bash "$ROOT_DIR/scripts/run_t5gemma2_1b_support_reduction_real1color.sh"
  ) 2>&1 | tee "$eval_root/eval.log"
  local status=${PIPESTATUS[0]}
  echo "[$(date -Is)] Eval condition=$condition status=$status" | tee -a "$eval_root/status.txt"
  return "$status"
}

run_eval_nonfatal() {
  local condition="$1"
  local checkpoint="$2"
  set +e
  run_eval "$condition" "$checkpoint"
  local status=$?
  set -e
  if [[ "$status" -ne 0 ]]; then
    echo "[$(date -Is)] Eval failed for $condition; continuing grid." | tee -a "$GRID_ROOT/failures.txt"
  fi
  return 0
}

run_condition_good_lora() {
  local condition="$1"
  local train_embed_head="$2"
  local subdir="$3"
  local run_root="$GRID_ROOT/$condition/pretrain"
  common_pretrain_env "$condition" "$run_root" "$subdir" "$GRID_PRETRAINING_EXAMPLES" "$GRID_PRETRAINING_STEPS" pretrain
  set_good_path_env
  set_lora_env "$train_embed_head"
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE=2
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=1
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=false
  set +e
  run_pretrain "$condition" "$subdir" "$GRID_PRETRAINING_EXAMPLES" "$GRID_PRETRAINING_STEPS" pretrain.log
  local status=$?
  set -e
  if [[ "$status" -ne 0 ]]; then
    echo "[$(date -Is)] Pretrain failed for $condition; skipping eval and continuing grid." | tee -a "$GRID_ROOT/failures.txt"
    return 0
  fi
  run_eval_nonfatal "$condition" "$MODEL_BASE/$subdir"
}

run_condition_badpath_original() {
  local condition="badpath_original_1k"
  local subdir="t5gemma2_1b_numericchars_badpath_original_1k_${STAMP}"
  local run_root="$GRID_ROOT/$condition/pretrain"
  common_pretrain_env "$condition" "$run_root" "$subdir" "$GRID_PRETRAINING_EXAMPLES" "$GRID_PRETRAINING_STEPS" pretrain
  set_badpath_same_encoding_env
  set_lora_env false
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE=2
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=1
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=true
  set +e
  run_pretrain "$condition" "$subdir" "$GRID_PRETRAINING_EXAMPLES" "$GRID_PRETRAINING_STEPS" pretrain.log
  local status=$?
  set -e
  if [[ "$status" -ne 0 ]]; then
    echo "[$(date -Is)] Pretrain failed for $condition; skipping eval and continuing grid." | tee -a "$GRID_ROOT/failures.txt"
    return 0
  fi
  run_eval_nonfatal "$condition" "$MODEL_BASE/$subdir"
}

run_full_ft_smoke_and_optional_1k() {
  local smoke_condition="fullft_good_smoke"
  local smoke_subdir="t5gemma2_1b_numericchars_fullft_good_smoke_${STAMP}"
  local smoke_root="$GRID_ROOT/$smoke_condition/pretrain"
  common_pretrain_env "$smoke_condition" "$smoke_root" "$smoke_subdir" "$FULL_FT_SMOKE_EXAMPLES" "$FULL_FT_SMOKE_STEPS" smoke
  set_good_path_env
  set_full_ft_env
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE=1
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=2
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=true
  export T5GEMMA2_1B_SAVE_STEPS="$FULL_FT_SMOKE_STEPS"
  set +e
  run_pretrain "$smoke_condition" "$smoke_subdir" "$FULL_FT_SMOKE_EXAMPLES" "$FULL_FT_SMOKE_STEPS" smoke.log
  local smoke_status=$?
  set -e
  echo "full_ft_smoke_status=$smoke_status" | tee "$GRID_ROOT/full_ft_smoke_status.txt"
  if [[ "$smoke_status" -ne 0 ]]; then
    echo "[$(date -Is)] Full FT smoke failed; skipping full_ft_good_1k."
    return 0
  fi
  if [[ ! "$RUN_FULL_FT_1K_IF_SMOKE_OK" =~ ^(1|true|yes|on)$ ]]; then
    echo "[$(date -Is)] Full FT smoke succeeded; RUN_FULL_FT_1K_IF_SMOKE_OK=$RUN_FULL_FT_1K_IF_SMOKE_OK, skipping 1k full FT."
    return 0
  fi

  local condition="fullft_good_1k"
  local subdir="t5gemma2_1b_numericchars_fullft_good_1k_${STAMP}"
  local run_root="$GRID_ROOT/$condition/pretrain"
  common_pretrain_env "$condition" "$run_root" "$subdir" "$GRID_PRETRAINING_EXAMPLES" "$GRID_PRETRAINING_STEPS" pretrain
  set_good_path_env
  set_full_ft_env
  export T5GEMMA2_1B_TRAIN_BATCH_SIZE=1
  export T5GEMMA2_1B_GRADIENT_ACCUMULATION_STEPS=2
  export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING=true
  export T5GEMMA2_1B_SAVE_STEPS="$GRID_PRETRAINING_STEPS"
  set +e
  run_pretrain "$condition" "$subdir" "$GRID_PRETRAINING_EXAMPLES" "$GRID_PRETRAINING_STEPS" pretrain.log
  local status=$?
  set -e
  if [[ "$status" -ne 0 ]]; then
    echo "[$(date -Is)] Full FT 1k pretrain failed; skipping full FT eval and continuing grid." | tee -a "$GRID_ROOT/failures.txt"
    return 0
  fi
  run_eval_nonfatal "$condition" "$MODEL_BASE/$subdir"
}

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true"
  cat "$GRID_ROOT/experiment_manifest.txt"
  exit 0
fi

echo "======================================================================"
echo "[$(date -Is)] Starting T5Gemma2 1B goodpath 1k grid with W&B"
echo "grid_root=$GRID_ROOT"
echo "wandb_project=$WANDB_PROJECT group=$WANDB_RUN_GROUP"
echo "======================================================================"

if [[ "${RUN_FULL_FT_CONDITION:-true}" =~ ^(1|true|yes|on)$ ]]; then
  run_full_ft_smoke_and_optional_1k
else
  echo "[$(date -Is)] Skipping full-FT condition because RUN_FULL_FT_CONDITION=$RUN_FULL_FT_CONDITION"
fi
if [[ "${RUN_GOOD_LORA_CONDITION:-true}" =~ ^(1|true|yes|on)$ ]]; then
  run_condition_good_lora good_lora_1k false "t5gemma2_1b_numericchars_good_lora_1k_${STAMP}"
else
  echo "[$(date -Is)] Skipping good_lora_1k because RUN_GOOD_LORA_CONDITION=$RUN_GOOD_LORA_CONDITION"
fi
if [[ "${RUN_GOOD_EMBEDHEAD_CONDITION:-true}" =~ ^(1|true|yes|on)$ ]]; then
  run_condition_good_lora good_embedhead_1k true "t5gemma2_1b_numericchars_good_embedhead_1k_${STAMP}"
else
  echo "[$(date -Is)] Skipping good_embedhead_1k because RUN_GOOD_EMBEDHEAD_CONDITION=$RUN_GOOD_EMBEDHEAD_CONDITION"
fi
if [[ "${RUN_BADPATH_CONDITION:-true}" =~ ^(1|true|yes|on)$ ]]; then
  run_condition_badpath_original
else
  echo "[$(date -Is)] Skipping badpath_original_1k because RUN_BADPATH_CONDITION=$RUN_BADPATH_CONDITION"
fi

echo "[$(date -Is)] Completed T5Gemma2 1B goodpath 1k grid."
