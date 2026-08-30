#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/ubuntu/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:?Set MODEL_NAME to the served model ID}"
SUMMARY_TAG="${SUMMARY_TAG:?Set SUMMARY_TAG to the summary artifact prefix}"
OUTPUT_TAG="${OUTPUT_TAG:?Set OUTPUT_TAG to a filesystem-safe output prefix}"
ID_FILE="${ID_FILE:-$ROOT_DIR/docs/experiments/sdg_arc2train_remaining19_20260824.txt}"
SUMMARY_ROOT="${SUMMARY_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_summaries}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_programs}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/scratch/sdg-bwrap-batch}"
CHALLENGES="${CHALLENGES:-$ROOT_DIR/data/arc-agi-2_training_challenges.json}"
SOLUTIONS="${SOLUTIONS:-$ROOT_DIR/data/arc-agi-2_training_solutions.json}"

mkdir -p "$OUTPUT_ROOT" "$SCRATCH_ROOT"
while IFS= read -r task_id; do
  [[ -z "$task_id" || "$task_id" == \#* ]] && continue
  summary="$SUMMARY_ROOT/${SUMMARY_TAG}_${task_id}_summary.json"
  output="$OUTPUT_ROOT/${OUTPUT_TAG}_${task_id}_program_consensus.json"
  if [[ ! -s "$summary" ]]; then
    echo "MISSING_SUMMARY $task_id path=$summary"
    continue
  fi
  if [[ -s "$output" ]]; then
    echo "SKIP $task_id existing=$output"
    continue
  fi
  echo "START $task_id"
  if "$PYTHON_BIN" -u "$ROOT_DIR/scripts/pilot_arc_sdg_programs.py" \
    --summary-record "$summary" \
    --challenges "$CHALLENGES" \
    --solutions "$SOLUTIONS" \
    --model-name "$MODEL_NAME" \
    --output "$output" \
    --scratch-root "$SCRATCH_ROOT" \
    --input-attempts "${INPUT_ATTEMPTS:-2}" \
    --output-attempts "${OUTPUT_ATTEMPTS:-12}" \
    --target-grids "${TARGET_GRIDS:-30}" \
    --max-tokens "${MAX_TOKENS:-12288}" \
    --temperature "${TEMPERATURE:-0.8}" \
    --top-p "${TOP_P:-0.95}" \
    --seed "${SEED:-20260861}" \
    --timeout-s "${TIMEOUT_S:-900}" \
    --sandbox-timeout-s "${SANDBOX_TIMEOUT_S:-15}" \
    --min-majority "${MIN_MAJORITY:-6}" \
    --min-pairs "${MIN_PAIRS:-12}" \
    --min-global-programs "${MIN_GLOBAL_PROGRAMS:-3}"; then
    echo "COMPLETE $task_id output=$output"
  else
    echo "FAILED $task_id"
  fi
done < "$ID_FILE"
