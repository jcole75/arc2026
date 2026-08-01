#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_training_state_noise_20260730}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PREDECESSOR_SESSION="${DRM_TRAIN_NOISE_PREDECESSOR_SESSION:-adversarial_assistant_repair1}"
PREDECESSOR_ROOT="${DRM_TRAIN_NOISE_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730_repair1}"
OUTPUT_ROOT="${DRM_TRAIN_NOISE_OUTPUT_ROOT:-$REMOTE_BASE/runs/training_state_noise_w1024_arc1easy24_20260730}"
RUNNER="$ROOT_DIR/scripts/run_training_state_noise_program_gh200.sh"

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/.queue.lock"
flock -n 8 || { echo "another train-noise queue worker holds the lock" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_ROOT/queue.log") 2>&1

block_forever() {
  local marker="$1"
  shift
  touch "$OUTPUT_ROOT/BLOCKED" "$OUTPUT_ROOT/$marker"
  while true; do
    echo "[$(date -Is)] blocked: $*"
    sleep 300
  done
}

[[ -s "$RUNNER" ]] || block_forever BLOCKED_MISSING_RUNNER "missing runner=$RUNNER"
echo "[$(date -Is)] queued training-state-noise after $PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
  sleep 60
done
[[ -e "$PREDECESSOR_ROOT/COMPLETE" ]] || {
  block_forever BLOCKED_INVALID_AAR "AAR exited without a valid COMPLETE"
}
[[ -s "$PREDECESSOR_ROOT/architecture_manifest.json" ]] || {
  block_forever BLOCKED_INVALID_AAR "AAR COMPLETE lacks architecture manifest"
}
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
  grep -q '[0-9]'; do
  echo "[$(date -Is)] waiting for exclusive GPU ownership"
  sleep 30
done
[[ ! -e "$OUTPUT_ROOT/COMPLETE" ]] || { echo "training-state-noise already complete"; exit 0; }
if ROOT_DIR="$ROOT_DIR" DRM_REMOTE_BASE="$REMOTE_BASE" \
  PYTHON_BIN="$PYTHON_BIN" DRM_TRAIN_NOISE_OUTPUT_ROOT="$OUTPUT_ROOT" \
  bash "$RUNNER" && [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "[$(date -Is)] training-state-noise completion contract satisfied"
  exit 0
fi
block_forever BLOCKED_EXPERIMENT_FAILURE \
  "training-state-noise runner exited without COMPLETE"
