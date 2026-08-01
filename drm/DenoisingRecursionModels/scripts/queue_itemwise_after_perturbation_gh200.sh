#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PREDECESSOR_SESSION="${DRM_ITEMWISE_PREDECESSOR_SESSION:-training_perturbation_factorial}"
PREDECESSOR_ROOT="${DRM_ITEMWISE_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/training_perturbation_factorial_w1024_20260731}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_itemwise_ttt_20260731}"
OUTPUT_ROOT="${DRM_ITEMWISE_OUTPUT_ROOT:-$REMOTE_BASE/runs/itemwise_ttt_w1024_shared_edit_arc1easy24_20260731}"
RUNNER="$ROOT_DIR/scripts/run_itemwise_ttt_compute_match_gh200.sh"

while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do sleep 60; done
if [[ ! -e "$PREDECESSOR_ROOT/COMPLETE" ]]; then
  mkdir -p "$OUTPUT_ROOT"
  touch "$OUTPUT_ROOT/BLOCKED_PREDECESSOR"
  while true; do sleep 3600; done
fi
set +e
DRM_ITEMWISE_OUTPUT_ROOT="$OUTPUT_ROOT" "$RUNNER"
status=$?
set -e
if (( status == 0 )) && [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  exit 0
fi
mkdir -p "$OUTPUT_ROOT"
touch "$OUTPUT_ROOT/BLOCKED"
while true; do sleep 3600; done
