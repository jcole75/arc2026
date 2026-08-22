#!/usr/bin/env bash
# Run Nested-AIRV evaluation on ARC-AGI-2 Holdout 30 with Qwen3.8-27B on GH200.
set -euo pipefail

ROOT="/home/ubuntu/arc2026"
PYTHON="/lambda/nfs/east-3/arc2026-drm/venv/bin/python"
OUT_DIR="/lambda/nfs/east-3/arc2026-drm/eval"
mkdir -p "$OUT_DIR" /home/ubuntu/tool-scratch

OUT_JSON="$OUT_DIR/qwen38_27b_arc2_holdout30_nested_airv3.json"
LOG_FILE="$OUT_DIR/qwen38_27b_arc2_holdout30_nested_airv3.run.log"

echo "[$(date -Is)] Starting Nested AIRV on ARC-2 Holdout 30 (30 tasks, 3 outer views, 8 parallel slots)..." | tee "$LOG_FILE"

cd "$ROOT"
"$PYTHON" -u scripts/eval_qwen38_27b_arc2_holdout30_nested_airv.py \
  --challenges "$ROOT/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json" \
  --solutions "$ROOT/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json" \
  --task-ids all \
  --outer-views identity,rot90,rot180 \
  --parallel-workers 8 \
  --scratch-root /home/ubuntu/tool-scratch \
  --root-path "$ROOT" \
  --base-url http://127.0.0.1:8085 \
  --max-tokens 24576 \
  --reasoning-effort xhigh \
  --reasoning-budget 16384 \
  --max-tool-rounds 12 \
  --output "$OUT_JSON" 2>&1 | tee -a "$LOG_FILE"

echo "[$(date -Is)] Nested AIRV on Holdout 30 complete! Output: $OUT_JSON" | tee -a "$LOG_FILE"
