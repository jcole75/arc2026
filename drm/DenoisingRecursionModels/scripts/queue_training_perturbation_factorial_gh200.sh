#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_training_perturbation_factorial_20260731}"
OUTPUT_ROOT="${DRM_PERTURB_OUTPUT_ROOT:-$REMOTE_BASE/runs/training_perturbation_factorial_w1024_20260731}"
RUNNER="$ROOT_DIR/scripts/run_training_perturbation_factorial_gh200.sh"

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/queue.lock"
flock -n 8 || { echo "another perturbation queue owns $OUTPUT_ROOT" >&2; exit 1; }
[[ -x "$RUNNER" ]] || { touch "$OUTPUT_ROOT/BLOCKED_MISSING_RUNNER"; exit 1; }
set +e
"$RUNNER"
status=$?
set -e
if (( status == 0 )) && [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "[$(date -Is)] perturbation completion contract satisfied"
  exit 0
fi
touch "$OUTPUT_ROOT/BLOCKED"
echo "[$(date -Is)] blocked: perturbation status=$status" | tee -a "$OUTPUT_ROOT/queue.log"
while true; do sleep 3600; done
