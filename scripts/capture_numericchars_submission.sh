#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to the run directory}"
PYTHON_BIN="${PYTHON_BIN:-${NUMERICCHARS_CAUSAL_PYTHON:-/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python}}"
SUBMISSION_PATH="${SUBMISSION_PATH:-$ROOT_DIR/submission.json}"
SOLUTIONS_PATH="${SOLUTIONS_PATH:-$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
SUBMISSION_MIN_MTIME_FILE="${SUBMISSION_MIN_MTIME_FILE:-}"
if [[ -z "$SUBMISSION_MIN_MTIME_FILE" ]]; then
  if [[ -f "$RUN_ROOT/capture_marker" ]]; then
    SUBMISSION_MIN_MTIME_FILE="$RUN_ROOT/capture_marker"
  elif [[ -f "$RUN_ROOT/qwen_capture_marker" ]]; then
    SUBMISSION_MIN_MTIME_FILE="$RUN_ROOT/qwen_capture_marker"
  fi
fi

mkdir -p "$RUN_ROOT"

if [[ ! -f "$SUBMISSION_PATH" ]]; then
  echo "[$(date -Is)] No submission found at $SUBMISSION_PATH; skipping capture."
  exit 0
fi

if [[ -n "$SUBMISSION_MIN_MTIME_FILE" && -f "$SUBMISSION_MIN_MTIME_FILE" ]]; then
  if [[ "$SUBMISSION_PATH" -ot "$SUBMISSION_MIN_MTIME_FILE" ]]; then
    echo "[$(date -Is)] Submission at $SUBMISSION_PATH is older than marker $SUBMISSION_MIN_MTIME_FILE; skipping stale capture."
    exit 0
  fi
fi

cp "$SUBMISSION_PATH" "$RUN_ROOT/submission.json"
echo "[$(date -Is)] Copied submission to $RUN_ROOT/submission.json"

if [[ -f "$SOLUTIONS_PATH" ]]; then
  (
    cd "$ROOT_DIR"
    "$PYTHON_BIN" scripts/score_submission.py "$RUN_ROOT/submission.json" "$SOLUTIONS_PATH" --no-html
  ) 2>&1 | tee "$RUN_ROOT/score.log"
else
  echo "[$(date -Is)] Solutions file missing at $SOLUTIONS_PATH; skipping score."
fi
