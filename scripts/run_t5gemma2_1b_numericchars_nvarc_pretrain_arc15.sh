#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/jcole75/arc2026}"
PY="${PY:-$ROOT/.venv/bin/python}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$ROOT/benchmark_results/t5gemma2_1b_numericchars_nvarc_arc15_$RUN_ID}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"

cd "$ROOT" || exit 1
mkdir -p "$OUT"

load_env() {
  if [[ "${ARC_SKIP_DOTENV:-false}" =~ ^(1|true|yes|on)$ ]]; then
    echo "Skipping $ROOT/.env because ARC_SKIP_DOTENV=$ARC_SKIP_DOTENV"
  elif [[ -f "$ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT/.env"
    set +a
  fi
  export HF_TOKEN="${HUGGINGFACE_TOKEN:-${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}}"
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
}

wait_for_gpu() {
  local idle_count=0
  while true; do
    local compute
    compute="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -z "$compute" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "GPU compute was idle for two polls; starting T5Gemma2 1B numericchars NVARC run."
        return 0
      fi
      echo "GPU compute is idle; waiting one more poll before starting."
    else
      idle_count=0
      echo "Waiting for GPU compute to go idle; active PIDs: $compute"
    fi
    sleep "$GPU_POLL_SECONDS"
  done
}

load_env

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export ARC_DATA_PATH="${ARC_DATA_PATH:-$ROOT/data/arc-agi-1-5_challenges.json}"
export DATA_PATH="$ARC_DATA_PATH"
export MODEL_CONFIG_MODULES="t5gemma2_1b_numericchars_nvarc"
export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="${T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH:-mindware/t5gemma2-1b-1b-custom-numericchars-dropvision}"
export MODEL_PATHS="$T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH"
export T5GEMMA2_1B_FAST_BACKEND="${T5GEMMA2_1B_FAST_BACKEND:-transformers}"
if [[ "$T5GEMMA2_1B_FAST_BACKEND" != "unsloth" ]]; then
  export ARC_DISABLE_UNSLOTH_IMPORT=1
fi

export TEST_MODE="${ARC15_EVAL_TEST_MODE:-false}"
export DETECT_TEST_MODE_ID="${ARC15_EVAL_DETECT_TEST_MODE_ID:-false}"
export TEST_MODE_NUM_TASKS="${ARC15_EVAL_NUM_TASKS:-4}"
export TEST_MODE_SAMPLE_SEED="${ARC15_EVAL_SAMPLE_SEED:-42}"
export TEST_MODE_TTT_ITEMS="${ARC15_EVAL_TTT_ITEMS:-48}"
export TEST_MODE_INFERENCE_ITEMS="${ARC15_EVAL_INFERENCE_ITEMS:-24}"
export GLOBAL_TTT_ENABLED="${GLOBAL_TTT_ENABLED:-true}"

export PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-${T5GEMMA2_1B_NVARC_PRETRAIN_EXAMPLES:-50000}}"
export PRETRAINING_STEPS="${PRETRAINING_STEPS:-${T5GEMMA2_1B_NVARC_PRETRAIN_STEPS:-10000}}"
export T5GEMMA2_1B_NVARC_HF_DATASET="${T5GEMMA2_1B_NVARC_HF_DATASET:-mindware/nvarc-augmented-rebuilt-v2-balanced}"
export T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR="${T5GEMMA2_1B_NVARC_PRETRAIN_SUBDIR:-t5gemma2_1b_numericchars_nvarc_v2_$RUN_ID}"
export T5GEMMA2_1B_TTT_ITEMS="${T5GEMMA2_1B_TTT_ITEMS:-20000}"
export T5GEMMA2_1B_INFERENCE_ITEMS="${T5GEMMA2_1B_INFERENCE_ITEMS:-5000}"
export T5GEMMA2_1B_MAX_INPUT_LENGTH="${T5GEMMA2_1B_MAX_INPUT_LENGTH:-8192}"
export T5GEMMA2_1B_MAX_TARGET_LENGTH="${T5GEMMA2_1B_MAX_TARGET_LENGTH:-1024}"
export T5GEMMA2_1B_MAX_GENERATION_LENGTH="${T5GEMMA2_1B_MAX_GENERATION_LENGTH:-1024}"
export T5GEMMA2_1B_GENERATION_USE_CACHE="${T5GEMMA2_1B_GENERATION_USE_CACHE:-false}"
export T5GEMMA2_1B_LEARNING_RATE="${T5GEMMA2_1B_LEARNING_RATE:-5e-5}"
export T5GEMMA2_1B_LORA_DROPOUT="${T5GEMMA2_1B_LORA_DROPOUT:-0.1}"
export T5GEMMA2_1B_LEFT_TRUNCATION="${T5GEMMA2_1B_LEFT_TRUNCATION:-true}"
export T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING="${T5GEMMA2_1B_USE_GRADIENT_CHECKPOINTING:-true}"
USER_T5GEMMA2_1B_TRAIN_BATCH_SIZE="${T5GEMMA2_1B_TRAIN_BATCH_SIZE:-}"
USER_T5GEMMA2_1B_EVAL_BATCH_SIZE="${T5GEMMA2_1B_EVAL_BATCH_SIZE:-}"

export ARC_PRETRAINED_DIR="${ARC_PRETRAINED_DIR:-/media/jcole75/Acer/arc2026-models/pretrained}"
export ARC_LOG_DIR="${ARC_LOG_DIR:-$OUT/logs}"
export ARC_TRAINING_LOG_DIR="${ARC_TRAINING_LOG_DIR:-$OUT/training_logs}"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-48}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1

echo "Output: $OUT"
echo "Model: $T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH"
echo "Dataset: $T5GEMMA2_1B_NVARC_HF_DATASET"
echo "Data: $ARC_DATA_PATH"
echo "Fast backend: $T5GEMMA2_1B_FAST_BACKEND"
echo "Pretraining: examples=$PRETRAINING_EXAMPLES steps=$PRETRAINING_STEPS"
echo "TTT/AIRV targets: ttt=$T5GEMMA2_1B_TTT_ITEMS inference=$T5GEMMA2_1B_INFERENCE_ITEMS"
echo "TEST_MODE=$TEST_MODE tasks=$TEST_MODE_NUM_TASKS (when true)"
echo "Pretrained output root: $ARC_PRETRAINED_DIR"

echo "=== GPU batch probe ==="
if [[ "${SKIP_GPU_PROBE:-false}" =~ ^(1|true|yes|on)$ && -f "$OUT/gpu_probe.log" ]]; then
  echo "Reusing existing probe log: $OUT/gpu_probe.log"
else
  "$PY" "$ROOT/scripts/probe_t5gemma2_1b_numericchars_gpu.py" \
    --model-path "$T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH" \
    --max-input-length "$T5GEMMA2_1B_MAX_INPUT_LENGTH" \
    --max-target-length "$T5GEMMA2_1B_MAX_TARGET_LENGTH" \
    | tee "$OUT/gpu_probe.log"
fi

TRAIN_BS="$(grep -E '^TRAIN_BATCH_SIZE=' "$OUT/gpu_probe.log" | tail -1 | cut -d= -f2- || true)"
EVAL_BS="$(grep -E '^EVAL_BATCH_SIZE=' "$OUT/gpu_probe.log" | tail -1 | cut -d= -f2- || true)"
if [[ -z "$USER_T5GEMMA2_1B_TRAIN_BATCH_SIZE" ]]; then
  if [[ -n "$TRAIN_BS" && "$TRAIN_BS" -gt 4 ]]; then
    TRAIN_BS=4
  fi
  if [[ -n "$TRAIN_BS" ]]; then
    export T5GEMMA2_1B_TRAIN_BATCH_SIZE="$TRAIN_BS"
  fi
fi
if [[ -z "$USER_T5GEMMA2_1B_EVAL_BATCH_SIZE" ]]; then
  if [[ -n "$EVAL_BS" && "$EVAL_BS" -gt 16 ]]; then
    EVAL_BS=16
  fi
  if [[ -n "$EVAL_BS" ]]; then
    export T5GEMMA2_1B_EVAL_BATCH_SIZE="$EVAL_BS"
  fi
fi
echo "Using train_batch_size=${T5GEMMA2_1B_TRAIN_BATCH_SIZE:-2} eval_batch_size=${T5GEMMA2_1B_EVAL_BATCH_SIZE:-8}"

if [[ "${SKIP_GPU_WAIT:-false}" =~ ^(1|true|yes|on)$ ]]; then
  echo "Skipping GPU idle wait (SKIP_GPU_WAIT=$SKIP_GPU_WAIT)."
else
  wait_for_gpu
fi

set +e
"$PY" -m src.main 2>&1 | tee "$OUT/run.log"
status=${PIPESTATUS[0]}
set -e

if [[ -f "$ROOT/submission.json" ]]; then
  cp "$ROOT/submission.json" "$OUT/submission.json"
fi

if [[ -f "$ROOT/submission.json" && -f "$ROOT/data/arc-agi-1-5_solutions.json" ]]; then
  set +e
  "$PY" scripts/score_submission.py "$ROOT/submission.json" "$ROOT/data/arc-agi-1-5_solutions.json" 2>&1 | tee "$OUT/score.log"
  score_status=${PIPESTATUS[0]}
  set -e
  if [[ "$score_status" -ne 0 ]]; then
    echo "Scoring command exited with status $score_status"
  fi
fi

echo "Finished T5Gemma2 1B numericchars NVARC ARC 1.5 run: $(date --iso-8601=seconds), status=$status"
exit "$status"
