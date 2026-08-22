#!/usr/bin/env bash
# Queue the stateful-REPL Nested-AIRV run behind an existing GH200 evaluator.
set -euo pipefail

ROOT="/home/ubuntu/arc2026"
PYTHON="/lambda/nfs/east-3/arc2026-drm/venv/bin/python"
EVAL_DIR="/lambda/nfs/east-3/arc2026-drm/eval"
DATA_DIR="$EVAL_DIR/qwen38_27b_arc2_holdout30_fast10"
ACTIVE_PID="${ACTIVE_PID:-2687612}"
OUT_JSON="${OUT_JSON:-$EVAL_DIR/qwen38_27b_arc2_holdout30_stateful_repl_forced2.json}"
LOG_FILE="${LOG_FILE:-$EVAL_DIR/qwen38_27b_arc2_holdout30_stateful_repl_forced2.run.log}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/lambda/nfs/east-3/arc2026-drm/tool-scratch-qwen38-stateful-repl-forced2}"

cd "$ROOT"
echo "[$(date -Is)] Queued behind GH200 evaluator PID $ACTIVE_PID" | tee "$LOG_FILE"
while kill -0 "$ACTIVE_PID" 2>/dev/null; do
  echo "[$(date -Is)] Waiting for active PID $ACTIVE_PID to finish..." | tee -a "$LOG_FILE"
  sleep 30
done

if [[ -e "$OUT_JSON" || -e "${OUT_JSON%.json}.checkpoint.json" ]]; then
  echo "[$(date -Is)] Refusing to overwrite existing stateful output/checkpoint: $OUT_JSON" | tee -a "$LOG_FILE"
  exit 1
fi

echo "[$(date -Is)] Active run ended; starting stateful Python REPL Nested-AIRV" | tee -a "$LOG_FILE"
exec "$PYTHON" -u scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
  --base-url http://127.0.0.1:8085 \
  --challenges "$DATA_DIR/challenges.json" \
  --solutions "$DATA_DIR/solutions.json" \
  --task-ids 16de56c4,53fb4810,dd6b8c4b,d35bdbdc,8f215267,abc82100,221dfab4,b6f77b65,247ef758,581f7754 \
  --output "$OUT_JSON" \
  --outer-views identity,rot90,rot180 \
  --parallel-workers 8 \
  --scratch-root "$SCRATCH_ROOT" \
  --root-path "$ROOT" \
  --max-tokens 24576 \
  --reasoning-budget 16384 \
  --max-tool-rounds 12 \
  --forced-verification-retries 2 \
  2>&1 | tee -a "$LOG_FILE"
