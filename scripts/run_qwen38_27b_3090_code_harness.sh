#!/usr/bin/env bash
# Serve Qwen3.8-27B on the local 3090 if needed, then run the code-harness eval.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EVAL_DIR="${QWEN38_EVAL_DIR:-/media/jcole75/8T/arc2026-models/qwen38/eval}"
BASE_URL="${QWEN38_HOST_URL:-http://127.0.0.1:8085}"
BACKEND="${1:-native}"
TASK_IDS="${2:-task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94}"
OUT_JSON="${EVAL_DIR}/arc15_hard10_qwen38_27b_code_harness_${BACKEND}.json"
LOG="${EVAL_DIR}/arc15_hard10_qwen38_27b_code_harness_${BACKEND}.run.log"

mkdir -p "$EVAL_DIR"
cd "$ROOT"

if ! curl -sf "${BASE_URL}/health" >/dev/null; then
  echo "Starting llama-server on 3090..."
  nohup "$ROOT/scripts/run_qwen38_27b_3090_server.sh" >/dev/null 2>&1 &
  echo "llama-server pid $!"
fi

PYTHON="${PYTHON:-python3}"
exec "$PYTHON" -u scripts/eval_qwen38_27b_code_harness.py \
  --backend "$BACKEND" \
  --base-url "$BASE_URL" \
  --task-ids "$TASK_IDS" \
  --output "$OUT_JSON" \
  --scratch-root "${EVAL_DIR}/scratch_code_harness_${BACKEND}" \
  --max-tool-rounds 16 \
  --intermediate-budget 16384 \
  --max-tokens 24576 \
  --timeout-s 3600 \
  --wait-s 300 \
  2>&1 | tee "$LOG"
