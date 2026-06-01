#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_DIR:-logs/codet5_small_support2_arc2_${STAMP}}"
mkdir -p "$RUN_DIR"

if [[ -n "${WAIT_FOR_PID:-}" ]]; then
  echo "[codet5-support2] waiting for pid ${WAIT_FOR_PID} before starting"
  while kill -0 "$WAIT_FOR_PID" 2>/dev/null; do
    sleep "${WAIT_POLL_SECONDS:-60}"
  done
fi

PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[codet5-support2] missing python executable: $PYTHON_BIN" >&2
  exit 1
fi

export VIRTUAL_ENV="$ROOT/.venv"
export PATH="$ROOT/.venv/bin:$PATH"

export PYTHONPATH="${PYTHONPATH:-.}"
export MODEL_CONFIG_MODULES="${MODEL_CONFIG_MODULES:-codet5_small}"
if [[ -z "${CODET5_SMALL_MODEL_PATH:-}" ]]; then
  if [[ -d /kaggle/input/codet5_small ]]; then
    export CODET5_SMALL_MODEL_PATH=/kaggle/input/codet5_small
  else
    export CODET5_SMALL_MODEL_PATH=Salesforce/codet5-small
  fi
else
  export CODET5_SMALL_MODEL_PATH
fi
export ARC_DATA_PATH="${ARC_DATA_PATH:-data/arc-agi-2_evaluation_challenges.json}"
export TEST_MODE="${TEST_MODE:-true}"
export TEST_MODE_NUM_TASKS="${TEST_MODE_NUM_TASKS:-30}"
export TEST_MODE_SAMPLE_SEED="${TEST_MODE_SAMPLE_SEED:-42}"
export TEST_MODE_TTT_ITEMS="${TEST_MODE_TTT_ITEMS:-20000}"
export TEST_MODE_INFERENCE_ITEMS="${TEST_MODE_INFERENCE_ITEMS:-5000}"
export TOTAL_TIME_MINUTES="${TOTAL_TIME_MINUTES:-180}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-5}"
export ARC_ENABLE_GIT_CHANGES_ARCHIVE="${ARC_ENABLE_GIT_CHANGES_ARCHIVE:-0}"
export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
export CODET5_USE_NOTEBOOK_RUNNER="${CODET5_USE_NOTEBOOK_RUNNER:-false}"
export CODET5_PROMPT_FORMAT="${CODET5_PROMPT_FORMAT:-legacy}"
export CODET5_EVAL_BATCH_SIZE="${CODET5_EVAL_BATCH_SIZE:-100}"
export CODET5_PREVIEW_INTERVAL_BATCHES="${CODET5_PREVIEW_INTERVAL_BATCHES:-5}"
export CODET5_SELF_TTT_ENABLED="${CODET5_SELF_TTT_ENABLED:-false}"

run_condition() {
  local label="$1"
  local support_pairs="$2"
  local log_path="$RUN_DIR/${label}.log"

  export RELOAD_PATH="$RUN_DIR/model_${label}"
  export SUBMISSION_PATH="$RUN_DIR/submission_${label}.json"
  rm -rf "$RELOAD_PATH"

  if [[ "$support_pairs" == "0" ]]; then
    unset CODET5_MAX_SUPPORT_PAIRS
    unset CODET5_TTT_MAX_SUPPORT_PAIRS
    unset CODET5_INFERENCE_MAX_SUPPORT_PAIRS
    echo "[codet5-support2] starting ${label}: full support pairs" | tee "$log_path"
  else
    export CODET5_MAX_SUPPORT_PAIRS="$support_pairs"
    unset CODET5_TTT_MAX_SUPPORT_PAIRS
    unset CODET5_INFERENCE_MAX_SUPPORT_PAIRS
    echo "[codet5-support2] starting ${label}: max support pairs=${support_pairs}" | tee "$log_path"
  fi

  echo "[codet5-support2] run dir: $RUN_DIR" | tee -a "$log_path"
  "$PYTHON_BIN" -u -m src.main 2>&1 | tee -a "$log_path"
}

run_condition support2 2

if [[ "${RUN_BASELINE:-1}" != "0" ]]; then
  run_condition full_support 0
fi

echo "[codet5-support2] complete. logs: $RUN_DIR"
