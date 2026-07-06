#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${REMOTE_BASE:-/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
RUN_BASE="${RUN_BASE:-$REMOTE_BASE/runs}"
PRETRAINED_BASE="${PRETRAINED_BASE:-$REMOTE_BASE/pretrained}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$REMOTE_BASE/hf_cache}"

WAIT_SESSION="${WAIT_SESSION:-t5gemma9b2b_ul2_longmix_15m_fullft}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"
PRETRAIN_RUN_ID="${PRETRAIN_RUN_ID:-t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_20260629_lambda}"
PRETRAIN_RUN_ROOT="${PRETRAIN_RUN_ROOT:-$RUN_BASE/$PRETRAIN_RUN_ID}"
PRETRAIN_CURRENT_MODEL_FILE="${PRETRAIN_CURRENT_MODEL_FILE:-$PRETRAIN_RUN_ROOT/state/current_model.txt}"

HOLDOUT_DIR="${HOLDOUT_DIR:-$REMOTE_BASE/arc_agi2_eval_holdout30}"
HOLDOUT_IDS_FILE="${HOLDOUT_IDS_FILE:-$HOLDOUT_DIR/holdout_ids.txt}"
ARC2_DATA="${ARC2_DATA:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json}"
ARC2_SOLUTIONS="${ARC2_SOLUTIONS:-$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json}"

TTT_ITEMS="${TTT_ITEMS:-128}"
INFERENCE_ITEMS="${INFERENCE_ITEMS:-50}"
MAX_INPUT_LENGTH="${MAX_INPUT_LENGTH:-8192}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-1024}"
MAX_GENERATION_LENGTH="${MAX_GENERATION_LENGTH:-1024}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
GRAD_ACC="${GRAD_ACC:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"

QUEUE_ROOT="${QUEUE_ROOT:-$RUN_BASE/t5gemma_9b2b_ul2_longmix_ttt128_airv50_after_pretrain_queue}"
QUEUE_LOG="$QUEUE_ROOT/queue.log"

cd "$ROOT_DIR"
mkdir -p "$QUEUE_ROOT"
exec > >(tee -a "$QUEUE_LOG") 2>&1

if [[ -f "$REMOTE_BASE/secrets.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$REMOTE_BASE/secrets.env"
  set +a
elif [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
  :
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
  [[ -f "$path/adapter_model.safetensors" || -f "$path/adapter_model.bin" || -f "$path/model.safetensors" || -f "$path/model.safetensors.index.json" || -f "$path/pytorch_model.bin" ]]
}

wait_for_session() {
  local session="$1"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[$(date -Is)] Waiting for tmux session '$session' to finish..."
    while tmux has-session -t "$session" 2>/dev/null; do
      sleep "$WAIT_POLL_SECONDS"
    done
  fi
  echo "[$(date -Is)] Session '$session' is not active."
}

wait_for_gpu_idle() {
  local idle_count=0
  while true; do
    local compute_pids
    compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -z "$compute_pids" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "[$(date -Is)] GPU compute idle for two polls."
        return 0
      fi
      echo "[$(date -Is)] GPU compute idle; confirming..."
    else
      idle_count=0
      echo "[$(date -Is)] Waiting for GPU idle; active PIDs: $compute_pids"
    fi
    sleep "$WAIT_POLL_SECONDS"
  done
}

resolve_final_model() {
  if [[ -n "${SOURCE_PRETRAINED_CKPT:-}" ]]; then
    printf '%s\n' "$SOURCE_PRETRAINED_CKPT"
    return 0
  fi
  if [[ -s "$PRETRAIN_CURRENT_MODEL_FILE" ]]; then
    tr -d '\r\n' < "$PRETRAIN_CURRENT_MODEL_FILE"
    printf '\n'
    return 0
  fi
  if [[ -d "$PRETRAINED_BASE/$PRETRAIN_RUN_ID" ]]; then
    find "$PRETRAINED_BASE/$PRETRAIN_RUN_ID" -maxdepth 1 -mindepth 1 -type d -name 'chunk_*' 2>/dev/null | sort | tail -1
  fi
}

echo "======================================================================"
echo "[$(date -Is)] T5Gemma 9B/2B UL2 longmix post-pretrain TTT/AIRV queue"
echo "wait_session=$WAIT_SESSION"
echo "pretrain_run_root=$PRETRAIN_RUN_ROOT"
echo "queue_log=$QUEUE_LOG"
echo "settings: ttt=$TTT_ITEMS airv=$INFERENCE_ITEMS input=$MAX_INPUT_LENGTH target=$MAX_TARGET_LENGTH gen=$MAX_GENERATION_LENGTH train_bs=$TRAIN_BATCH_SIZE ga=$GRAD_ACC eval_bs=$EVAL_BATCH_SIZE"
echo "======================================================================"

require_file "$HOLDOUT_IDS_FILE"
require_file "$ARC2_DATA"
require_file "$ARC2_SOLUTIONS"

wait_for_session "$WAIT_SESSION"
wait_for_gpu_idle

FINAL_MODEL="$(resolve_final_model)"
if [[ -z "$FINAL_MODEL" || ! -d "$FINAL_MODEL" ]]; then
  echo "ERROR: could not resolve final checkpoint directory; FINAL_MODEL='$FINAL_MODEL'" >&2
  exit 1
fi
if ! has_model_weights "$FINAL_MODEL"; then
  echo "ERROR: resolved checkpoint lacks model weights: $FINAL_MODEL" >&2
  exit 1
fi

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-t5gemma_9b2b_ul2_longmix_postpretrain_arc2_holdout30_ttt${TTT_ITEMS}_airv${INFERENCE_ITEMS}_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-$RUN_BASE/$RUN_NAME}"
HOLDOUT_IDS="$(paste -sd, "$HOLDOUT_IDS_FILE")"
mkdir -p "$RUN_ROOT" "$RUN_ROOT/wandb" "$RUN_ROOT/logs" "$RUN_ROOT/training_logs" "$RUN_ROOT/reload" "$HF_CACHE_DIR"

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

export ARC_ENABLE_WANDB="${ARC_ENABLE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-t5gemma9b2b}"
export WANDB_NAME="$RUN_NAME"
export WANDB_RUN_NAME="$RUN_NAME"
export WANDB_TAGS="${WANDB_TAGS:-t5gemma-9b2b-ul2-it,numericchars,longmix,arc2-holdout30,eval-only,ttt128,airv50,8192,gh200}"
export WANDB_DIR="$RUN_ROOT/wandb"

export RUN_NAME="$RUN_NAME"
export RUN_ROOT="$RUN_ROOT"
export DATA_PATH="$ARC2_DATA"
export ARC_DATA_PATH="$ARC2_DATA"
export SOLUTIONS_PATH="$ARC2_SOLUTIONS"
export TEST_MODE=true
export DETECT_TEST_MODE_ID=false
export TEST_MODE_TASK_IDS="$HOLDOUT_IDS"
export TEST_MODE_NUM_TASKS=30
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TTT_ITEMS="$TTT_ITEMS"
export TEST_MODE_INFERENCE_ITEMS="$INFERENCE_ITEMS"
export GLOBAL_TTT_ENABLED=true
export SE="${SE:-1}"

export MODEL_CONFIG_MODULES=t5gemma_9b2b_ul2_it_numericchars_nvarc
export MODEL_PATHS="$FINAL_MODEL"
export T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH="$FINAL_MODEL"
export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$FINAL_MODEL"
export T5GEMMA_9B2B_FAST_BACKEND=transformers

export ARC_PRETRAINED_DIR="$PRETRAINED_BASE"
export ARC_LOG_DIR="$RUN_ROOT/logs"
export ARC_TRAINING_LOG_DIR="$RUN_ROOT/training_logs"
export RELOAD_PATH="$RUN_ROOT/reload"

export PRETRAINING_EXAMPLES=0
export PRETRAINING_STEPS=0
export T5GEMMA_9B2B_NVARC_PRETRAIN_EXAMPLES=0
export T5GEMMA_9B2B_NVARC_PRETRAIN_STEPS=0
export T5GEMMA_9B2B_REQUIRE_PRETRAINING_SUCCESS=false

export T5GEMMA_9B2B_TTT_ENABLED=true
export T5GEMMA_9B2B_AIRV_ENABLED=true
export T5GEMMA_9B2B_TTT_ITEMS="$TTT_ITEMS"
export T5GEMMA_9B2B_INFERENCE_ITEMS="$INFERENCE_ITEMS"
export T5GEMMA_9B2B_TTT_SUPPORT_PAIR_MODE=original
export T5GEMMA_9B2B_INFERENCE_SUPPORT_PAIR_MODE=original
export T5GEMMA_9B2B_TTT_SUPPORT_PACK_POLICY=anchor_then_left_trunc
export T5GEMMA_9B2B_INFERENCE_SUPPORT_PACK_POLICY=anchor_then_left_trunc
export T5GEMMA_9B2B_TTT_MAX_SUPPORT_PAIRS=-1
export T5GEMMA_9B2B_INFERENCE_MAX_SUPPORT_PAIRS=-1
export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS=true
export T5GEMMA_9B2B_MATCH_TTT_AUGMENTATIONS_FALLBACK=none
export T5GEMMA_9B2B_TASK_GROUP_SIZE=1
export T5GEMMA_9B2B_GROUP_ITEMIZED_TEST_ITEMS=true

export ARC_SAFE_UNIFORM_CROP="${ARC_SAFE_UNIFORM_CROP:-1}"
export ARC_SAFE_UNIFORM_CROP_BORDER_ONLY="${ARC_SAFE_UNIFORM_CROP_BORDER_ONLY:-0}"
export T5GEMMA_9B2B_SAFE_UNIFORM_CROP="${T5GEMMA_9B2B_SAFE_UNIFORM_CROP:-$ARC_SAFE_UNIFORM_CROP}"
export T5GEMMA_9B2B_SAFE_UNIFORM_CROP_BORDER_ONLY="${T5GEMMA_9B2B_SAFE_UNIFORM_CROP_BORDER_ONLY:-$ARC_SAFE_UNIFORM_CROP_BORDER_ONLY}"

export T5GEMMA_9B2B_MAX_INPUT_LENGTH="$MAX_INPUT_LENGTH"
export T5GEMMA_9B2B_MAX_TARGET_LENGTH="$MAX_TARGET_LENGTH"
export T5GEMMA_9B2B_MAX_GENERATION_LENGTH="$MAX_GENERATION_LENGTH"
export T5GEMMA_9B2B_LEFT_TRUNCATION=true
export T5GEMMA_9B2B_GENERATION_USE_CACHE=true
export T5GEMMA_9B2B_USE_GRADIENT_CHECKPOINTING=true
export T5GEMMA_9B2B_USE_BF16=true
export T5GEMMA_9B2B_TRAIN_BATCH_SIZE="$TRAIN_BATCH_SIZE"
export T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS="$GRAD_ACC"
export T5GEMMA_9B2B_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
export T5GEMMA_9B2B_LOAD_IN_4BIT="${T5GEMMA_9B2B_LOAD_IN_4BIT:-false}"
export T5GEMMA_9B2B_LEARNING_RATE="${T5GEMMA_9B2B_LEARNING_RATE:-5e-5}"
export T5GEMMA_9B2B_WEIGHT_DECAY="${T5GEMMA_9B2B_WEIGHT_DECAY:-0.01}"
export T5GEMMA_9B2B_WARMUP_RATIO="${T5GEMMA_9B2B_WARMUP_RATIO:-0.03}"
export T5GEMMA_9B2B_LORA_ENABLED=true
export T5GEMMA_9B2B_LORA_R="${T5GEMMA_9B2B_LORA_R:-16}"
export T5GEMMA_9B2B_LORA_ALPHA="${T5GEMMA_9B2B_LORA_ALPHA:-32}"
export T5GEMMA_9B2B_LORA_DROPOUT="${T5GEMMA_9B2B_LORA_DROPOUT:-0.1}"
export T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD=false
export T5GEMMA_9B2B_LORA_MODULES_TO_SAVE=""
export T5GEMMA_9B2B_SAVE_STEPS="${T5GEMMA_9B2B_SAVE_STEPS:-1000}"
export T5GEMMA_9B2B_SAVE_ADAPTER_ONLY=true
export T5GEMMA_9B2B_SAVE_OPTIMIZER=false
export SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-72}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-30}"

cat > "$RUN_ROOT/experiment_manifest.txt" <<EOF
run_name=$RUN_NAME
base_model=$FINAL_MODEL
pretrain_run_id=$PRETRAIN_RUN_ID
data_path=$DATA_PATH
solutions_path=$SOLUTIONS_PATH
test_mode_task_ids=$TEST_MODE_TASK_IDS
pretraining=skipped_existing_full_checkpoint
ttt_items=$T5GEMMA_9B2B_TTT_ITEMS
inference_items=$T5GEMMA_9B2B_INFERENCE_ITEMS
max_input_length=$T5GEMMA_9B2B_MAX_INPUT_LENGTH
max_target_length=$T5GEMMA_9B2B_MAX_TARGET_LENGTH
max_generation_length=$T5GEMMA_9B2B_MAX_GENERATION_LENGTH
support_pack_policy=$T5GEMMA_9B2B_TTT_SUPPORT_PACK_POLICY
safe_uniform_crop=$T5GEMMA_9B2B_SAFE_UNIFORM_CROP
safe_uniform_crop_border_only=$T5GEMMA_9B2B_SAFE_UNIFORM_CROP_BORDER_ONLY
generation_use_cache=$T5GEMMA_9B2B_GENERATION_USE_CACHE
train_batch_size=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE
gradient_accumulation_steps=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS
eval_batch_size=$T5GEMMA_9B2B_EVAL_BATCH_SIZE
load_in_4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT
use_bf16=$T5GEMMA_9B2B_USE_BF16
lora_r=$T5GEMMA_9B2B_LORA_R
lora_alpha=$T5GEMMA_9B2B_LORA_ALPHA
notes=Queued post-pretraining GH200 eval for the full-finetuned 9B/2B UL2 numericchars longmix model.
EOF

echo
echo "======================================================================"
echo "[$(date -Is)] Starting T5Gemma 9B/2B UL2 longmix ARC2 holdout30 TTT/AIRV"
echo "run_name=$RUN_NAME"
echo "checkpoint=$FINAL_MODEL"
echo "settings: ttt=$T5GEMMA_9B2B_TTT_ITEMS airv=$T5GEMMA_9B2B_INFERENCE_ITEMS input=$T5GEMMA_9B2B_MAX_INPUT_LENGTH target=$T5GEMMA_9B2B_MAX_TARGET_LENGTH gen=$T5GEMMA_9B2B_MAX_GENERATION_LENGTH train_bs=$T5GEMMA_9B2B_TRAIN_BATCH_SIZE ga=$T5GEMMA_9B2B_GRADIENT_ACCUMULATION_STEPS eval_bs=$T5GEMMA_9B2B_EVAL_BATCH_SIZE 4bit=$T5GEMMA_9B2B_LOAD_IN_4BIT"
echo "======================================================================"

if [[ "${DRY_RUN:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "DRY_RUN=true; not launching src.main."
  exit 0
fi

set +e
"$PYTHON_BIN" -m src.main 2>&1 | tee "$RUN_ROOT/run.log"
status=${PIPESTATUS[0]}
set -e

echo "[$(date -Is)] T5Gemma 9B/2B UL2 longmix TTT/AIRV eval finished with status=$status"
exit "$status"
