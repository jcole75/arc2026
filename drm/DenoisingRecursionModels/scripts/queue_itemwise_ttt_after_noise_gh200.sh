#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_itemwise_ttt_20260731}"
PREDECESSOR_SESSION="${DRM_ITEMWISE_PREDECESSOR_SESSION:-training_state_noise_after_aar}"
PREDECESSOR_ROOT="${DRM_ITEMWISE_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/training_state_noise_w1024_arc1easy24_20260730_repair2}"
OUTPUT_ROOT="${DRM_ITEMWISE_OUTPUT_ROOT:-$REMOTE_BASE/runs/itemwise_ttt_w1024_shared_edit_arc1easy24_20260731}"
LOG_ROOT="${DRM_ITEMWISE_QUEUE_ROOT:-${OUTPUT_ROOT}_queue}"

mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/queue.log") 2>&1
echo "[$(date -Is)] queued itemwise TTT after $PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do sleep 60; done
[[ -f "$PREDECESSOR_ROOT/COMPLETE" ]] || {
  touch "$LOG_ROOT/BLOCKED_PREDECESSOR"
  echo "[$(date -Is)] blocked: training-state-noise predecessor lacks COMPLETE"
  while true; do sleep 300; done
}
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]; do
  echo "[$(date -Is)] waiting for GPU to become idle"
  sleep 30
done

set +e
RUNNER="$ROOT_DIR/scripts/run_itemwise_ttt_compute_match_gh200.sh"
ROOT_DIR="$ROOT_DIR" DRM_REMOTE_BASE="$REMOTE_BASE" \
  DRM_ITEMWISE_OUTPUT_ROOT="$OUTPUT_ROOT" \
  bash "$RUNNER"
status=$?
set -e
if (( status != 0 )) || [[ ! -f "$OUTPUT_ROOT/COMPLETE" ]]; then
  mkdir -p "$OUTPUT_ROOT"
  touch "$OUTPUT_ROOT/BLOCKED"
  echo "[$(date -Is)] blocked: itemwise runner status=$status"
  while true; do sleep 300; done
fi
echo "[$(date -Is)] itemwise TTT complete"
