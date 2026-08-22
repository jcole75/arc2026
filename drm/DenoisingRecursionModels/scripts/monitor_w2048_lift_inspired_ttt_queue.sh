#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_lift_inspired_ttt_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_lift_inspired_ttt_20260809}"
LOG="$BASE/run_logs/drm_w2048_lift_inspired_ttt_20260809.log"
SESSION=drm_w2048_lift_inspired_ttt_20260809
MARKER="$RUN_ROOT/LIFT_INSPIRED_TTT_COMPLETE"
POLL_SECONDS="${DRM_MONITOR_POLL_SECONDS:-60}"
RESTART_SECONDS="${DRM_MONITOR_RESTART_SECONDS:-300}"

mkdir -p "$BASE/run_logs"
while ! test -f "$MARKER"; do
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    test -s "$ROOT/scripts/run_gh200_w2048_lift_inspired_ttt.sh" || {
      echo "[$(date -Is)] LIFT-inspired launcher missing: $ROOT" >&2
      exit 1
    }
    tmux new-session -d -s "$SESSION" \
      "cd '$ROOT' && while true; do bash scripts/run_gh200_w2048_lift_inspired_ttt.sh && exit 0; rc=\$?; echo [\$(date -Is)] lift_ttt_watchdog_restart rc=\$rc; sleep '$RESTART_SECONDS'; done >> '$LOG' 2>&1"
    echo "[$(date -Is)] relaunched LIFT-inspired TTT session=$SESSION"
  fi
  sleep "$POLL_SECONDS"
done

echo "[$(date -Is)] LIFT-inspired TTT terminal marker present; monitor exiting"
