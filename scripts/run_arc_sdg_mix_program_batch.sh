#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/ubuntu/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:?Set MODEL_NAME to the served model ID}"
SOURCE_TAG="${SOURCE_TAG:?Set SOURCE_TAG to the source-summary artifact prefix}"
MIX_TAG="${MIX_TAG:?Set MIX_TAG to a filesystem-safe output prefix}"
PROGRAM_TAG="${PROGRAM_TAG:-$MIX_TAG}"
PAIR_FILE="${PAIR_FILE:-$ROOT_DIR/docs/experiments/sdg_arc2train_mix4_20260824.tsv}"
SUMMARY_ROOT="${SUMMARY_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_summaries}"
MIX_ROOT="${MIX_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_mixes}"
PROGRAM_ROOT="${PROGRAM_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_programs}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/scratch/sdg-bwrap-mixes}"
CHALLENGES="${CHALLENGES:-$ROOT_DIR/data/arc-agi-2_training_challenges.json}"
SOLUTIONS="${SOLUTIONS:-$ROOT_DIR/data/arc-agi-2_training_solutions.json}"

mkdir -p "$MIX_ROOT" "$PROGRAM_ROOT" "$SCRATCH_ROOT"
while IFS=$'\t' read -r task_a task_b; do
  [[ -z "$task_a" || "$task_a" == \#* ]] && continue
  source_a="$SUMMARY_ROOT/${SOURCE_TAG}_${task_a}_summary.json"
  source_b="$SUMMARY_ROOT/${SOURCE_TAG}_${task_b}_summary.json"
  mix="$MIX_ROOT/${MIX_TAG}_${task_a}_${task_b}_summary.json"
  output="$PROGRAM_ROOT/${PROGRAM_TAG}_${task_a}_${task_b}_program_consensus.json"
  if [[ ! -s "$source_a" || ! -s "$source_b" ]]; then
    echo "MISSING_SOURCE $task_a $task_b"
    continue
  fi
  if [[ ! -s "$mix" ]]; then
    echo "MIX_START $task_a $task_b"
    if ! "$PYTHON_BIN" -u "$ROOT_DIR/scripts/generate_arc_sdg_mix_summary.py" \
      --summary-a "$source_a" \
      --summary-b "$source_b" \
      --model-name "$MODEL_NAME" \
      --output "$mix" \
      --thinking "${THINKING:-off}" \
      --max-tokens "${MIX_MAX_TOKENS:-12288}" \
      --temperature "${MIX_TEMPERATURE:-0.9}" \
      --top-p "${TOP_P:-0.95}" \
      --seed "${SEED:-20260901}"; then
      echo "MIX_FAILED $task_a $task_b"
      continue
    fi
  else
    echo "MIX_SKIP $task_a $task_b existing=$mix"
  fi
  if [[ -s "$output" ]]; then
    echo "PROGRAM_SKIP $task_a $task_b existing=$output"
    continue
  fi
  echo "PROGRAM_START $task_a $task_b"
  if "$PYTHON_BIN" -u "$ROOT_DIR/scripts/pilot_arc_sdg_programs.py" \
    --summary-record "$mix" \
    --challenges "$CHALLENGES" \
    --solutions "$SOLUTIONS" \
    --model-name "$MODEL_NAME" \
    --output "$output" \
    --scratch-root "$SCRATCH_ROOT" \
    --input-attempts "${INPUT_ATTEMPTS:-4}" \
    --output-attempts "${OUTPUT_ATTEMPTS:-12}" \
    --target-grids "${TARGET_GRIDS:-30}" \
    --max-tokens "${PROGRAM_MAX_TOKENS:-12288}" \
    --temperature "${PROGRAM_TEMPERATURE:-0.8}" \
    --top-p "${TOP_P:-0.95}" \
    --seed "${SEED:-20260901}" \
    --timeout-s "${TIMEOUT_S:-900}" \
    --sandbox-timeout-s "${SANDBOX_TIMEOUT_S:-15}" \
    --min-majority "${MIN_MAJORITY:-6}" \
    --min-pairs "${MIN_PAIRS:-12}" \
    --min-global-programs "${MIN_GLOBAL_PROGRAMS:-3}" \
    --no-require-demo-exact; then
    echo "PROGRAM_COMPLETE $task_a $task_b output=$output"
  else
    echo "PROGRAM_FAILED $task_a $task_b"
  fi
done < "$PAIR_FILE"
