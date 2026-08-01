#!/usr/bin/env bash
set -euo pipefail

# Durable handoff from the cyclic-single-layer experiment into the gated
# recurrence-grammar program. This waiter never owns the GPU while its
# predecessor is alive.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_recurrence_grammar_next24_20260730}"
PREDECESSOR_SESSION="${DRM_GRAMMAR_PREDECESSOR_SESSION:-cyclic_single_after_nested_repair}"
OUTPUT_ROOT="${DRM_GRAMMAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/recurrence_grammar_next24_w1024_20260730}"
RUNNER="$ROOT_DIR/scripts/run_recurrence_grammar_next24_gh200.sh"

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/.queue.lock"
if ! flock -n 8; then
  echo "another recurrence-grammar queue worker holds $OUTPUT_ROOT/.queue.lock" >&2
  exit 1
fi
exec > >(tee -a "$OUTPUT_ROOT/queue.log") 2>&1

for required in "$RUNNER" "$ROOT_DIR/pretrain.py"; do
  if [[ ! -s "$required" ]]; then
    echo "missing recurrence-grammar source dependency: $required" >&2
    exit 1
  fi
done

echo "[$(date -Is)] queued recurrence grammar after $PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] waiting for predecessor session=$PREDECESSOR_SESSION"
  sleep 60
done

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
  grep -q '[0-9]'; do
  echo "[$(date -Is)] waiting for exclusive GH200 ownership"
  sleep 30
done

if [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "[$(date -Is)] recurrence-grammar program already complete"
  exit 0
fi

echo "[$(date -Is)] starting recurrence-grammar program"
ROOT_DIR="$ROOT_DIR" \
DRM_REMOTE_BASE="$REMOTE_BASE" \
DRM_GRAMMAR_OUTPUT_ROOT="$OUTPUT_ROOT" \
  exec bash "$RUNNER"
