#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
STAMP="${T5GEMMA2_GIOTTO_SMOKE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
CHECKPOINT_ROOT="${T5GEMMA2_GIOTTO_CHECKPOINT_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624}"
CHECKPOINTS_RAW="${T5GEMMA2_GIOTTO_CHECKPOINTS:-chunk_0035}"

cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
fi
mkdir -p logs

MASTER_LOG="logs/t5gemma2_1b_giotto_digits_smoke_${STAMP}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[$(date -Is)] T5Gemma2 1B Giotto digits smoke started"
echo "root=$ROOT_DIR"
echo "python=$PYTHON_BIN"
echo "checkpoint_root=$CHECKPOINT_ROOT"
echo "checkpoints=$CHECKPOINTS_RAW"
echo "master_log=$MASTER_LOG"

if [[ -n "${WAIT_FOR_PID:-}" ]]; then
  echo "[$(date -Is)] Waiting for PID $WAIT_FOR_PID before starting"
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
    sleep "${WAIT_FOR_PID_SLEEP_SECONDS:-60}"
  done
  echo "[$(date -Is)] PID $WAIT_FOR_PID is gone; continuing"
fi

export PYTHONPATH="$ROOT_DIR"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export DATA_PATH="${DATA_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
export ARC_DATA_PATH="$DATA_PATH"
export TEST_MODE="${TEST_MODE:-1}"
export DETECT_TEST_MODE_ID="${DETECT_TEST_MODE_ID:-false}"
export ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS="${ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS:-true}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-1}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TASK_IDS="${TEST_MODE_TASK_IDS:-}"
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-12}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-10}"

export MODEL_CONFIG_MODULES="t5gemma2_1b_numericchars_giotto"
export T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH="${T5GEMMA2_1B_GIOTTO_MAX_INPUT_LENGTH:-2048}"
export T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH="${T5GEMMA2_1B_GIOTTO_MAX_TARGET_LENGTH:-1024}"
export T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH="${T5GEMMA2_1B_GIOTTO_MAX_GENERATION_LENGTH:-1024}"
export T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE="${T5GEMMA2_1B_GIOTTO_EVAL_BATCH_SIZE:-2}"
export T5GEMMA2_1B_GIOTTO_USE_DYNAMIC_BATCHING="${T5GEMMA2_1B_GIOTTO_USE_DYNAMIC_BATCHING:-false}"
export T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS="${T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS:-2}"
export T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE="${T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE:-2}"
export T5GEMMA2_1B_GIOTTO_RETURN_TOP_K="${T5GEMMA2_1B_GIOTTO_RETURN_TOP_K:-2}"
export T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K="${T5GEMMA2_1B_GIOTTO_CANDIDATE_POOL_TOP_K:-4}"
export T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT="${T5GEMMA2_1B_GIOTTO_SCORING_CANDIDATE_LIMIT:-4}"
export T5GEMMA2_1B_GIOTTO_SCORING_BATCH_SIZE="${T5GEMMA2_1B_GIOTTO_SCORING_BATCH_SIZE:-4}"
export T5GEMMA2_1B_GIOTTO_SCORING_USE_D4="${T5GEMMA2_1B_GIOTTO_SCORING_USE_D4:-false}"
export T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT="${T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT:-true}"
export T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE="${T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE:-8}"
export T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS="${T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS:-1}"
export T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS="${T5GEMMA2_1B_GIOTTO_TTT_MAX_ITEMS:-16}"
export T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS="${T5GEMMA2_1B_GIOTTO_TTT_COLOR_PERMUTATIONS:-1}"
export T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS="${T5GEMMA2_1B_GIOTTO_TTT_DEMO_REORDERS:-1}"
export T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4="${T5GEMMA2_1B_GIOTTO_TTT_USE_ALL_D4:-true}"

IFS=',' read -r -a CHECKPOINTS <<< "$CHECKPOINTS_RAW"
for raw_checkpoint in "${CHECKPOINTS[@]}"; do
  checkpoint="${raw_checkpoint// /}"
  [[ -z "$checkpoint" ]] && continue
  if [[ "$checkpoint" = /* ]]; then
    model_path="$checkpoint"
    label="$(basename "$checkpoint")"
  else
    model_path="$CHECKPOINT_ROOT/$checkpoint"
    label="$checkpoint"
  fi
  if [[ ! -f "$model_path/adapter_config.json" && ! -f "$model_path/config.json" ]]; then
    echo "[$(date -Is)] Missing checkpoint/model files: $model_path" >&2
    exit 2
  fi

  export T5GEMMA2_1B_NUMERICCHARS_MODEL_PATH="$model_path"
  report_prefix="t5gemma2_1b_giotto_digits_${label}_${STAMP}"
  run_log="logs/${report_prefix}.phase.log"

  echo "[$(date -Is)] Running $label"
  echo "model_path=$model_path"
  echo "data=$DATA_PATH tasks=$TEST_MODE_NUM_TASKS views=$T5GEMMA2_1B_GIOTTO_GENERATION_NUM_VIEWS beam=$T5GEMMA2_1B_GIOTTO_GENERATION_BEAM_SIZE skip_ttt=$T5GEMMA2_1B_GIOTTO_SKIP_TASK_TTT train_bs=$T5GEMMA2_1B_GIOTTO_TRAIN_BATCH_SIZE grad_acc=$T5GEMMA2_1B_GIOTTO_GRADIENT_ACCUMULATION_STEPS"

  set +e
  "$PYTHON_BIN" -m src.main_implicit_grid_search \
    --report-prefix "$report_prefix" \
    --title "T5Gemma2 1B Giotto digits smoke ${label}" \
    --run-title "t5gemma2_1b_giotto_digits_${label}_combo{combo_id}" \
    2>&1 | tee "$run_log"
  status="${PIPESTATUS[0]}"
  set -e

  echo "[$(date -Is)] Finished $label with status $status"
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
done

echo "[$(date -Is)] T5Gemma2 1B Giotto digits smoke complete"
