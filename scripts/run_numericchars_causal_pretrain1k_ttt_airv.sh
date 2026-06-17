#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${NUMERICCHARS_CAUSAL_PYTHON:-/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"

: "${NUMERICCHARS_PREFIX:?Set NUMERICCHARS_PREFIX, e.g. GEMMA4_12B_NUMERICCHARS}"
: "${NUMERICCHARS_MODEL_CONFIG_MODULE:?Set NUMERICCHARS_MODEL_CONFIG_MODULE}"
: "${NUMERICCHARS_MODEL_PATH:?Set NUMERICCHARS_MODEL_PATH}"
: "${NUMERICCHARS_RUN_SLUG:?Set NUMERICCHARS_RUN_SLUG}"

RUN_NAME="${RUN_NAME:-${NUMERICCHARS_RUN_SLUG}_pretrain1k_ttt${NUMERICCHARS_TTT_ITEMS:-128}_airv${NUMERICCHARS_INFERENCE_ITEMS:-50}_hard3_${RUN_STAMP}}"
RUN_ROOT="${RUN_ROOT:-/media/jcole75/8T/arc2026-runs/${RUN_NAME}}"
SHORT_TMP="${SHORT_TMP:-/media/jcole75/8T/tmp/${NUMERICCHARS_RUN_SLUG}_${RUN_STAMP}}"

mkdir -p "$RUN_ROOT" \
  "$RUN_ROOT/logs" \
  "$SHORT_TMP" \
  "/media/jcole75/8T/cache" \
  "/media/jcole75/8T/arc2026-models/pretrained" \
  "/media/jcole75/8T/hf_cache"

cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TMPDIR="$SHORT_TMP"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/media/jcole75/8T/cache/xdg}"
export TORCH_HOME="${TORCH_HOME:-/media/jcole75/8T/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/media/jcole75/8T/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/media/jcole75/8T/cache/cuda}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/media/jcole75/8T/cache/pip}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/media/jcole75/8T/cache/matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/media/jcole75/8T/cache/numba}"
export WANDB_DIR="${WANDB_DIR:-/media/jcole75/8T/cache/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/media/jcole75/8T/cache/wandb-cache}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-/media/jcole75/8T/cache/wandb-config}"
export HF_HOME="${HF_HOME:-/media/jcole75/8T/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/media/jcole75/8T/hf_cache/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/media/jcole75/8T/hf_cache/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/media/jcole75/8T/hf_cache/transformers}"
export HF_XET_CACHE="${HF_XET_CACHE:-/media/jcole75/8T/hf_cache/xet}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

export MODEL_CONFIG_MODULES="$NUMERICCHARS_MODEL_CONFIG_MODULE"
export MODEL_PATHS="$NUMERICCHARS_MODEL_PATH"
export "${NUMERICCHARS_PREFIX}_MODEL_PATH=$NUMERICCHARS_MODEL_PATH"
export "${NUMERICCHARS_PREFIX}_HF_DATASET=${NUMERICCHARS_HF_DATASET:-/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced}"

export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TEST_MODE=true
export DETECT_TEST_MODE_ID=false
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-task_11,task_20,task_21}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-3}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export GLOBAL_TTT_ENABLED=true
export SE="${SE:-1}"

export ARC_PRETRAINED_DIR="${ARC_PRETRAINED_DIR:-/media/jcole75/8T/arc2026-models/pretrained}"
export RELOAD_PATH="${RELOAD_PATH:-$RUN_ROOT/model_fine_tuned}"
export ARC_LOG_DIR="$RUN_ROOT/logs"
export PRESERVE_FINETUNED_MODEL="${PRESERVE_FINETUNED_MODEL:-false}"
export PRETRAINING_FORCE_OVERWRITE="${PRETRAINING_FORCE_OVERWRITE:-true}"

export "${NUMERICCHARS_PREFIX}_PRETRAIN_SUBDIR=${NUMERICCHARS_PRETRAIN_SUBDIR:-${RUN_NAME}_pretrained}"
export "${NUMERICCHARS_PREFIX}_PRETRAIN_STEPS=${NUMERICCHARS_PRETRAIN_STEPS:-1000}"
export "${NUMERICCHARS_PREFIX}_PRETRAIN_EXAMPLES=${NUMERICCHARS_PRETRAIN_EXAMPLES:-10000}"
export "${NUMERICCHARS_PREFIX}_TTT_ITEMS=${NUMERICCHARS_TTT_ITEMS:-128}"
export "${NUMERICCHARS_PREFIX}_INFERENCE_ITEMS=${NUMERICCHARS_INFERENCE_ITEMS:-50}"

export "${NUMERICCHARS_PREFIX}_MAX_INPUT_LENGTH=${NUMERICCHARS_MAX_INPUT_LENGTH:-2048}"
export "${NUMERICCHARS_PREFIX}_MAX_TARGET_LENGTH=${NUMERICCHARS_MAX_TARGET_LENGTH:-1024}"
export "${NUMERICCHARS_PREFIX}_MAX_GENERATION_LENGTH=${NUMERICCHARS_MAX_GENERATION_LENGTH:-1024}"
export "${NUMERICCHARS_PREFIX}_MAX_LENGTH=${NUMERICCHARS_MAX_LENGTH:-2048}"
export "${NUMERICCHARS_PREFIX}_LEFT_TRUNCATION=${NUMERICCHARS_LEFT_TRUNCATION:-true}"
export "${NUMERICCHARS_PREFIX}_LOAD_IN_4BIT=${NUMERICCHARS_LOAD_IN_4BIT:-true}"
export "${NUMERICCHARS_PREFIX}_USE_GRADIENT_CHECKPOINTING=${NUMERICCHARS_USE_GRADIENT_CHECKPOINTING:-true}"
export "${NUMERICCHARS_PREFIX}_TRAIN_BATCH_SIZE=${NUMERICCHARS_TRAIN_BATCH_SIZE:-1}"
export "${NUMERICCHARS_PREFIX}_GRADIENT_ACCUMULATION_STEPS=${NUMERICCHARS_GRADIENT_ACCUMULATION_STEPS:-8}"
export "${NUMERICCHARS_PREFIX}_EVAL_BATCH_SIZE=${NUMERICCHARS_EVAL_BATCH_SIZE:-4}"
export "${NUMERICCHARS_PREFIX}_USE_DYNAMIC_BATCHING=${NUMERICCHARS_USE_DYNAMIC_BATCHING:-false}"
export "${NUMERICCHARS_PREFIX}_TASK_GROUP_SIZE=${NUMERICCHARS_TASK_GROUP_SIZE:-1}"
export "${NUMERICCHARS_PREFIX}_PREPROCESS_WORKERS=${NUMERICCHARS_PREPROCESS_WORKERS:-0}"

{
  echo "[$(date -Is)] run_name=$RUN_NAME"
  echo "[$(date -Is)] run_root=$RUN_ROOT"
  echo "[$(date -Is)] config_module=$MODEL_CONFIG_MODULES"
  echo "[$(date -Is)] env_prefix=$NUMERICCHARS_PREFIX"
  echo "[$(date -Is)] model=$NUMERICCHARS_MODEL_PATH"
  echo "[$(date -Is)] hf_dataset=${NUMERICCHARS_HF_DATASET:-/media/jcole75/8T/1aaa-2026-arc-data/nvarc_augmented_rebuilt_v2_balanced}"
  echo "[$(date -Is)] data=$DATA_PATH"
  echo "[$(date -Is)] task_ids=$TEST_MODE_TASK_IDS"
  echo "[$(date -Is)] pretrain_steps=${NUMERICCHARS_PRETRAIN_STEPS:-1000} pretrain_examples=${NUMERICCHARS_PRETRAIN_EXAMPLES:-10000}"
  echo "[$(date -Is)] ttt_items=${NUMERICCHARS_TTT_ITEMS:-128} inference_items=${NUMERICCHARS_INFERENCE_ITEMS:-50}"
  echo "[$(date -Is)] max_length=${NUMERICCHARS_MAX_LENGTH:-2048} input=${NUMERICCHARS_MAX_INPUT_LENGTH:-2048} target=${NUMERICCHARS_MAX_TARGET_LENGTH:-1024}"
  echo "[$(date -Is)] tmpdir=$TMPDIR"
  echo "[$(date -Is)] cache xdg=$XDG_CACHE_HOME torch=$TORCH_HOME triton=$TRITON_CACHE_DIR cuda=$CUDA_CACHE_PATH pip=$PIP_CACHE_DIR"
  echo "[$(date -Is)] reload_path=$RELOAD_PATH arc_pretrained_dir=$ARC_PRETRAINED_DIR"
  echo "[$(date -Is)] python=$PYTHON_BIN"
  df -h / /media/jcole75/8T 2>/dev/null || true
} | tee "$RUN_ROOT/run_config.log"

touch "$RUN_ROOT/capture_marker"
rm -f "$ROOT_DIR/submission.json"
"$PYTHON_BIN" -m src.main 2>&1 | tee "$RUN_ROOT/run.log"

PYTHON_BIN="$PYTHON_BIN" RUN_ROOT="$RUN_ROOT" ROOT_DIR="$ROOT_DIR" SUBMISSION_MIN_MTIME_FILE="$RUN_ROOT/capture_marker" \
  bash "$ROOT_DIR/scripts/capture_numericchars_submission.sh"
