#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PREDECESSOR_ROOT="${DRM_ITEMWISE_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/training_perturbation_factorial_w1024_20260731}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_itemwise_ttt_20260731_repair1}"
OUTPUT_ROOT="${DRM_ITEMWISE_OUTPUT_ROOT:-$REMOTE_BASE/runs/itemwise_ttt_w1024_shared_edit_arc1easy24_20260731}"
RUNNER="$ROOT_DIR/scripts/run_itemwise_ttt_compute_match_gh200.sh"

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/repair1_queue.lock"
flock -n 8 || { echo "another itemwise repair owns $OUTPUT_ROOT" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_ROOT/repair1_queue.log") 2>&1

for required in "$PREDECESSOR_ROOT/COMPLETE" "$OUTPUT_ROOT/BLOCKED" \
  "$OUTPUT_ROOT/protocol.json" "$OUTPUT_ROOT/data/itemwise_manifest.json" "$RUNNER"; do
  [[ -e "$required" ]] || {
    touch "$OUTPUT_ROOT/BLOCKED_REPAIR1_PREFLIGHT"
    echo "missing repair prerequisite: $required" >&2
    while true; do sleep 3600; done
  }
done

if ! command -v nvidia-smi >/dev/null 2>&1; then
  touch "$OUTPUT_ROOT/BLOCKED_REPAIR1_MISSING_NVIDIA_SMI"
  while true; do sleep 3600; done
fi
compute_owners="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "${compute_owners//[[:space:]]/}" ]]; then
  touch "$OUTPUT_ROOT/BLOCKED_REPAIR1_GPU_BUSY"
  echo "refusing repair while GPU compute owners exist: ${compute_owners//$'\n'/,}" >&2
  while true; do sleep 3600; done
fi

set +e
DRM_ITEMWISE_ALLOW_REPAIR=1 \
DRM_ITEMWISE_ADAPT_EPOCHS=4000 \
DRM_ITEMWISE_OUTPUT_ROOT="$OUTPUT_ROOT" \
"$RUNNER"
status=$?
set -e
if (( status == 0 )) && [[ -e "$OUTPUT_ROOT/COMPLETE" ]] \
  && [[ -s "$OUTPUT_ROOT/summary.json" ]]; then
  echo "[$(date -Is)] itemwise repair completion contract satisfied"
  exit 0
fi

touch "$OUTPUT_ROOT/BLOCKED_REPAIR1"
echo "[$(date -Is)] itemwise repair blocked status=$status"
while true; do sleep 3600; done
