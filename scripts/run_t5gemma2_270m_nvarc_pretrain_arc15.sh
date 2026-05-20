#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/jcole75/arc2026}"
PY="${PY:-/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-$ROOT/benchmark_results/t5gemma2_270m_nvarc_pretrain_arc15_$RUN_ID}"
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
        echo "GPU compute was idle for two polls; starting T5Gemma2 270M NVARC pretrain ARC 1.5 test."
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
export MODEL_CONFIG_MODULES="t5gemma2_270m_nvarc_pretrain"
export T5GEMMA2_270M_MODEL_PATH="${T5GEMMA2_270M_MODEL_PATH:-google/t5gemma-2-270m-270m}"
export MODEL_PATHS="$T5GEMMA2_270M_MODEL_PATH"
export T5GEMMA2_270M_FAST_BACKEND="${T5GEMMA2_270M_FAST_BACKEND:-transformers}"
if [[ "$T5GEMMA2_270M_FAST_BACKEND" != "unsloth" ]]; then
  export ARC_DISABLE_UNSLOTH_IMPORT=1
fi

export TEST_MODE="${ARC15_EVAL_TEST_MODE:-${ARC15_PRETRAIN_TEST_MODE:-true}}"
export DETECT_TEST_MODE_ID="${ARC15_EVAL_DETECT_TEST_MODE_ID:-${ARC15_PRETRAIN_DETECT_TEST_MODE_ID:-false}}"
export TEST_MODE_NUM_TASKS="${ARC15_EVAL_NUM_TASKS:-${ARC15_PRETRAIN_NUM_TASKS:-2}}"
export TEST_MODE_SAMPLE_SEED="${ARC15_EVAL_SAMPLE_SEED:-${ARC15_PRETRAIN_SAMPLE_SEED:-42}}"
export TEST_MODE_TTT_ITEMS="${ARC15_EVAL_TTT_ITEMS:-${ARC15_PRETRAIN_TTT_ITEMS:-24}}"
export TEST_MODE_INFERENCE_ITEMS="${ARC15_EVAL_INFERENCE_ITEMS:-${ARC15_PRETRAIN_INFERENCE_ITEMS:-24}}"
export GLOBAL_TTT_ENABLED="${GLOBAL_TTT_ENABLED:-true}"

# This pretraining phase reads the NVARC pretrain file, not ARC 1.5 data.
export PRETRAINING_EXAMPLES="${PRETRAINING_EXAMPLES:-${T5GEMMA2_270M_NVARC_PRETRAIN_EXAMPLES:-512}}"
export PRETRAINING_STEPS="${PRETRAINING_STEPS:-${T5GEMMA2_270M_NVARC_PRETRAIN_STEPS:-128}}"
export PRETRAINING_SAMPLE_MODE="${PRETRAINING_SAMPLE_MODE:-reservoir}"
export T5GEMMA2_270M_NVARC_PRETRAIN_SUBDIR="${T5GEMMA2_270M_NVARC_PRETRAIN_SUBDIR:-t5gemma2_270m_nvarc_legacy_$RUN_ID}"
export T5GEMMA2_270M_MAX_INPUT_LENGTH="${T5GEMMA2_270M_MAX_INPUT_LENGTH:-4096}"
export T5GEMMA2_270M_MAX_TARGET_LENGTH="${T5GEMMA2_270M_MAX_TARGET_LENGTH:-1024}"
export T5GEMMA2_270M_MAX_GENERATION_LENGTH="${T5GEMMA2_270M_MAX_GENERATION_LENGTH:-1024}"
export T5GEMMA2_270M_GENERATION_USE_CACHE="${T5GEMMA2_270M_GENERATION_USE_CACHE:-false}"
export T5GEMMA2_270M_EVAL_BATCH_SIZE="${T5GEMMA2_270M_EVAL_BATCH_SIZE:-16}"
export T5GEMMA2_270M_NUM_BEAMS="${T5GEMMA2_270M_NUM_BEAMS:-1}"
export T5GEMMA2_270M_NUM_RETURN_SEQUENCES="${T5GEMMA2_270M_NUM_RETURN_SEQUENCES:-1}"
export T5GEMMA2_270M_LEARNING_RATE="${T5GEMMA2_270M_LEARNING_RATE:-5e-5}"
export T5GEMMA2_270M_GRADIENT_ACCUMULATION_STEPS="${T5GEMMA2_270M_GRADIENT_ACCUMULATION_STEPS:-2}"
export T5GEMMA2_270M_LORA_DROPOUT="${T5GEMMA2_270M_LORA_DROPOUT:-0.05}"

export ARC_PRETRAINED_DIR="${ARC_PRETRAINED_DIR:-/media/jcole75/Acer/arc2026-models/pretrained}"
export ARC_LOG_DIR="${ARC_LOG_DIR:-$OUT/logs}"
export ARC_TRAINING_LOG_DIR="${ARC_TRAINING_LOG_DIR:-$OUT/training_logs}"
export TOTAL_TIME_MINUTES="${TOTAL_TIME_MINUTES:-180}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-5}"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_DISABLE_MEMORY_MAPPING=1

echo "Output: $OUT"
echo "Model: $T5GEMMA2_270M_MODEL_PATH"
echo "Data: $ARC_DATA_PATH"
echo "Fast backend: $T5GEMMA2_270M_FAST_BACKEND"
echo "Learning rate: $T5GEMMA2_270M_LEARNING_RATE"
echo "Pretraining: examples=$PRETRAINING_EXAMPLES steps=$PRETRAINING_STEPS sample_mode=$PRETRAINING_SAMPLE_MODE"
echo "ARC 1.5 test mode: tasks=$TEST_MODE_NUM_TASKS ttt_items=$TEST_MODE_TTT_ITEMS inference_items=$TEST_MODE_INFERENCE_ITEMS"
echo "Generation: batch=$T5GEMMA2_270M_EVAL_BATCH_SIZE beams=$T5GEMMA2_270M_NUM_BEAMS returns=$T5GEMMA2_270M_NUM_RETURN_SEQUENCES max_len=$T5GEMMA2_270M_MAX_GENERATION_LENGTH use_cache=$T5GEMMA2_270M_GENERATION_USE_CACHE"
echo "Pretrained output root: $ARC_PRETRAINED_DIR"

wait_for_gpu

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

echo "Finished T5Gemma2 270M NVARC pretrain ARC 1.5 test: $(date --iso-8601=seconds), status=$status"
exit "$status"
