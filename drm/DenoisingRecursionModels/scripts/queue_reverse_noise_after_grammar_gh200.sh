#!/usr/bin/env bash
set -euo pipefail

# GPU-idle queue waiter: grammar -> reverse/noise -> protected width-1280.
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_reverse_noise_20260730}"
PREDECESSOR_SESSION="${DRM_REVERSE_PREDECESSOR_SESSION:-recurrence_grammar_next24}"
OUTPUT_ROOT="${DRM_REVERSE_OUTPUT_ROOT:-$REMOTE_BASE/runs/reverse_noise_w1024_arc1_20260730}"
GRAMMAR_ROOT="${DRM_GRAMMAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/recurrence_grammar_next24_w1024_20260730}"
RUNNER="$ROOT_DIR/scripts/run_reverse_noise_program_gh200.sh"

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/.queue.lock"
flock -n 8 || { echo "another reverse/noise queue worker owns $OUTPUT_ROOT" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_ROOT/queue.log") 2>&1
[[ -s "$RUNNER" && -s "$ROOT_DIR/pretrain.py" ]] || { echo "missing reverse/noise source contract" >&2; exit 1; }

echo "[$(date -Is)] queued reverse/noise program after $PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do sleep 60; done
if [[ ! -e "$GRAMMAR_ROOT/COMPLETE" ]]; then
  touch "$OUTPUT_ROOT/BLOCKED_MISSING_GRAMMAR_COMPLETE"
  while true; do
    echo "[$(date -Is)] blocked: predecessor exited without $GRAMMAR_ROOT/COMPLETE"
    sleep 300
  done
fi
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; do sleep 30; done
[[ ! -e "$OUTPUT_ROOT/COMPLETE" ]] || { echo "[$(date -Is)] program already complete"; exit 0; }
if ROOT_DIR="$ROOT_DIR" DRM_REMOTE_BASE="$REMOTE_BASE" \
  DRM_REVERSE_OUTPUT_ROOT="$OUTPUT_ROOT" bash "$RUNNER" \
  && [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "[$(date -Is)] reverse/noise completion contract satisfied"
  exit 0
fi
touch "$OUTPUT_ROOT/BLOCKED_EXPERIMENT_FAILURE"
while true; do
  echo "[$(date -Is)] blocked: reverse/noise program exited without a valid COMPLETE contract"
  sleep 300
done
