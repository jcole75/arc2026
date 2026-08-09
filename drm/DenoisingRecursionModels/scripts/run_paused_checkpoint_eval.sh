#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_PID:?Set TRAIN_PID to the live pretraining worker PID}"
: "${CHECKPOINT:?Set CHECKPOINT to an atomic step_N checkpoint}"
: "${EVAL_DATASET:?Set EVAL_DATASET to the combined support/query dataset}"
: "${EVAL_OUTPUT_DIR:?Set EVAL_OUTPUT_DIR to the evaluation artifact root}"

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ADAPT_EPOCHS="${ADAPT_EPOCHS:-64}"
EVAL_GLOBAL_BATCH_SIZE="${EVAL_GLOBAL_BATCH_SIZE:-64}"

if [[ ! -s "$CHECKPOINT" ]]; then
  echo "Checkpoint is missing or empty: $CHECKPOINT" >&2
  exit 2
fi
if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
  echo "Trainer PID is not alive: $TRAIN_PID" >&2
  exit 3
fi

trainer_resumed=0
resume_trainer() {
  if [[ "$trainer_resumed" -eq 0 ]] && kill -0 "$TRAIN_PID" 2>/dev/null; then
    kill -CONT "$TRAIN_PID" 2>/dev/null || true
    trainer_resumed=1
    echo "[$(date -Is)] Resumed trainer PID $TRAIN_PID"
  fi
}
trap resume_trainer EXIT INT TERM

kill -STOP "$TRAIN_PID"
mkdir -p "$EVAL_OUTPUT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "[$(date -Is)] Starting support-only checkpoint eval"
echo "checkpoint=$CHECKPOINT"
echo "dataset=$EVAL_DATASET adapt_epochs=$ADAPT_EPOCHS batch=$EVAL_GLOBAL_BATCH_SIZE"
echo "output=$EVAL_OUTPUT_DIR trainer_pid=$TRAIN_PID"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader

"$PYTHON_BIN" adapt_and_evaluate_checkpoint.py \
  --checkpoint "$CHECKPOINT" \
  --data-path "$EVAL_DATASET" \
  --output-dir "$EVAL_OUTPUT_DIR" \
  --adapt-epochs "$ADAPT_EPOCHS" \
  "global_batch_size=$EVAL_GLOBAL_BATCH_SIZE"

echo "[$(date -Is)] Checkpoint eval complete"
