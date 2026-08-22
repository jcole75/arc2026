#!/usr/bin/env bash
set -u

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_confidence_reference_scheduler_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_confidence_reference_scheduler_rl_20260810}"
LOG="${DRM_LOG:-$BASE/run_logs/drm_w2048_confidence_reference_scheduler_rl_20260810.log}"
MARKER="$RUN_ROOT/CONFIDENCE_REFERENCE_SCHEDULER_COMPLETE"

mkdir -p "$RUN_ROOT" "$(dirname "$LOG")"
while ! test -f "$MARKER"; do
  echo "[$(date -Is)] starting or resuming conditional confidence-reference scheduler" >> "$LOG"
  (
    cd "$ROOT"
    bash scripts/run_gh200_w2048_confidence_reference_scheduler_rl.sh
  ) >> "$LOG" 2>&1
  status=$?
  if test -f "$MARKER"; then
    break
  fi
  echo "[$(date -Is)] launcher exited status=$status without terminal marker; retrying in 60s" >> "$LOG"
  sleep 60
done
echo "[$(date -Is)] conditional confidence-reference scheduler reached terminal marker" >> "$LOG"
