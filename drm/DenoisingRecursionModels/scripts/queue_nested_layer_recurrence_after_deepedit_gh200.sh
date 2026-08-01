#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PREDECESSOR_SESSION="${DRM_NESTED_PREDECESSOR_SESSION:-deepedit_w1024_phasepairs}"
OUTPUT_ROOT="${DRM_NESTED_OUTPUT_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/nested_layer_recurrence_w1024_phasepairs_arc1easy24_20260729}"

mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/queue.log") 2>&1

echo "[$(date -Is)] nested recurrence queued behind session=$PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] waiting for predecessor session=$PREDECESSOR_SESSION"
  sleep 30
done

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -q '[0-9]'; do
  echo "[$(date -Is)] predecessor ended but GPU is still occupied"
  sleep 15
done

cd "$ROOT_DIR"
exec bash scripts/run_nested_layer_recurrence_gh200.sh
