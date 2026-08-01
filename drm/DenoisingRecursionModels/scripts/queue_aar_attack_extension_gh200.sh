#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_aar_attack_extension_20260731}"
PREDECESSOR_SESSION="${DRM_ATTACK_EXT_PREDECESSOR_SESSION:-adversarial_assistant_repair1}"
PREDECESSOR_ROOT="${DRM_ATTACK_EXT_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730_repair2}"
OUTPUT_ROOT="${DRM_ATTACK_EXT_OUTPUT_ROOT:-$REMOTE_BASE/runs/aar_attack_extension_w1024_easy24_arc15hard10_20260731}"
QUEUE_ROOT="${DRM_ATTACK_EXT_QUEUE_ROOT:-${OUTPUT_ROOT}_queue}"

mkdir -p "$QUEUE_ROOT"
exec > >(tee -a "$QUEUE_ROOT/queue.log") 2>&1
echo "[$(date -Is)] queued attack extension after $PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do sleep 60; done
[[ -f "$PREDECESSOR_ROOT/COMPLETE" ]] || {
  touch "$QUEUE_ROOT/BLOCKED_PREDECESSOR"
  echo "[$(date -Is)] blocked: AAR predecessor lacks COMPLETE"
  while true; do sleep 300; done
}
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sed '/^[[:space:]]*$/d')" ]]; do
  sleep 30
done

set +e
RUNNER="$ROOT_DIR/scripts/run_aar_attack_extension_gh200.sh"
ROOT_DIR="$ROOT_DIR" DRM_REMOTE_BASE="$REMOTE_BASE" \
  DRM_ATTACK_EXT_OUTPUT_ROOT="$OUTPUT_ROOT" bash "$RUNNER"
status=$?
set -e
if (( status != 0 )) || [[ ! -f "$OUTPUT_ROOT/COMPLETE" ]]; then
  mkdir -p "$OUTPUT_ROOT"
  touch "$OUTPUT_ROOT/BLOCKED"
  echo "[$(date -Is)] blocked: attack extension status=$status"
  while true; do sleep 300; done
fi
echo "[$(date -Is)] attack extension complete"
