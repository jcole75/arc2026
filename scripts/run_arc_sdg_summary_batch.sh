#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/ubuntu/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:?Set MODEL_NAME to the served model ID}"
MODEL_TAG="${MODEL_TAG:?Set MODEL_TAG to a filesystem-safe model label}"
ID_FILE="${ID_FILE:-$ROOT_DIR/docs/experiments/sdg_arc2train_first20_20260824.txt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_summaries}"
CHALLENGES="${CHALLENGES:-$ROOT_DIR/data/arc-agi-2_training_challenges.json}"
SOLUTIONS="${SOLUTIONS:-$ROOT_DIR/data/arc-agi-2_training_solutions.json}"

mkdir -p "$OUTPUT_ROOT"
while IFS= read -r task_id; do
  [[ -z "$task_id" || "$task_id" == \#* ]] && continue
  output="$OUTPUT_ROOT/${MODEL_TAG}_${task_id}_summary.json"
  if [[ -s "$output" ]]; then
    echo "SKIP $task_id existing=$output"
    continue
  fi
  echo "START $task_id"
  "$PYTHON_BIN" -u "$ROOT_DIR/scripts/generate_arc_sdg_summary.py" \
    --challenges "$CHALLENGES" \
    --solutions "$SOLUTIONS" \
    --task-id "$task_id" \
    --model-name "$MODEL_NAME" \
    --output "$output" \
    --thinking "${THINKING:-off}" \
    --max-tokens "${MAX_TOKENS:-8192}" \
    --temperature "${TEMPERATURE:-0.7}" \
    --top-p "${TOP_P:-0.95}" \
    --seed "${SEED:-20260824}"
done < "$ID_FILE"
