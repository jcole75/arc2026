#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PREDECESSOR_SESSION="${DRM_ELASTIC_PREDECESSOR_SESSION:-itemwise_ttt_after_perturbation}"
PREDECESSOR_ROOT="${DRM_ELASTIC_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/itemwise_ttt_w1024_shared_edit_arc1easy24_20260731}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_elastic_dense_anytime_20260731}"
OUTPUT_ROOT="${DRM_ELASTIC_OUTPUT_ROOT:-$REMOTE_BASE/runs/elastic_dense_anytime_w1024_arc1_20260731}"
RUNNER="$ROOT_DIR/scripts/run_elastic_dense_anytime_gh200.sh"

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/queue.lock"
flock -n 8 || { echo "another elastic queue owns $OUTPUT_ROOT" >&2; exit 1; }
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do sleep 60; done
if [[ ! -e "$PREDECESSOR_ROOT/COMPLETE" ]]; then
  touch "$OUTPUT_ROOT/BLOCKED_PREDECESSOR"
  echo "predecessor lacks COMPLETE: $PREDECESSOR_ROOT" >> "$OUTPUT_ROOT/queue.log"
  while true; do sleep 3600; done
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  touch "$OUTPUT_ROOT/BLOCKED_MISSING_NVIDIA_SMI"
  echo "nvidia-smi is required for the GPU-owner handoff barrier" >> "$OUTPUT_ROOT/queue.log"
  while true; do sleep 3600; done
fi
# A predecessor can write COMPLETE just before its CUDA process fully exits.
# Do not overlap even that short tail with the real-batch equivalence proof.
while true; do
  set +e
  compute_owners="$(
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>>"$OUTPUT_ROOT/queue.log"
  )"
  query_status=$?
  set -e
  if (( query_status != 0 )); then
    touch "$OUTPUT_ROOT/BLOCKED_GPU_OWNER_QUERY"
    echo "nvidia-smi compute-owner query failed status=$query_status" >> "$OUTPUT_ROOT/queue.log"
    while true; do sleep 3600; done
  fi
  if [[ -z "${compute_owners//[[:space:]]/}" ]]; then
    echo "[$(date -Is)] GPU compute-owner handoff barrier satisfied" >> "$OUTPUT_ROOT/queue.log"
    break
  fi
  echo "[$(date -Is)] waiting for predecessor GPU owners: ${compute_owners//$'\n'/,}" >> "$OUTPUT_ROOT/queue.log"
  sleep 30
done
if [[ ! -x "$RUNNER" ]]; then
  touch "$OUTPUT_ROOT/BLOCKED_MISSING_RUNNER"
  while true; do sleep 3600; done
fi
set +e
DRM_ELASTIC_OUTPUT_ROOT="$OUTPUT_ROOT" "$RUNNER"
status=$?
set -e
if (( status == 0 )) && [[ -e "$OUTPUT_ROOT/COMPLETE" ]] \
  && [[ -s "$OUTPUT_ROOT/COMPLETE.json" ]]; then
  echo "[$(date -Is)] elastic dense anytime completion contract satisfied"
  exit 0
fi
touch "$OUTPUT_ROOT/BLOCKED"
echo "[$(date -Is)] blocked: elastic status=$status" | tee -a "$OUTPUT_ROOT/queue.log"
while true; do sleep 3600; done
