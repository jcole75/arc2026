#!/usr/bin/env bash
# Wait for a local eval PID, then start the next named harness split on the 3090.
set -euo pipefail
WAIT_PID="${1:?wait pid}"
SPLIT="${2:?hard11|holdout_fast10}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EVAL_DIR="${QWEN38_EVAL_DIR:-/media/jcole75/8T/arc2026-models/qwen38/eval}"
OUT="${EVAL_DIR}/arc_${SPLIT}_qwen38_27b_code_harness_native.json"
LOG="${EVAL_DIR}/arc_${SPLIT}_qwen38_27b_code_harness_native.run.log"
SCRATCH="${EVAL_DIR}/scratch_code_harness_${SPLIT}"

cd "$ROOT"
if kill -0 "$WAIT_PID" 2>/dev/null; then
  echo "waiting for pid $WAIT_PID before $SPLIT"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
fi
echo "starting $SPLIT at $(date -Is)"
export PYTHONUNBUFFERED=1
python3 -u scripts/eval_qwen38_27b_code_harness.py \
  --backend native \
  --split "$SPLIT" \
  --base-url http://127.0.0.1:8085 \
  --output "$OUT" \
  --scratch-root "$SCRATCH" \
  --max-tool-rounds 16 \
  --intermediate-budget 24576 \
  --max-tokens 32768 \
  --timeout-s 3600 \
  --wait-s 30 \
  2>&1 | stdbuf -oL tee "$LOG"
exit "${PIPESTATUS[0]}"
