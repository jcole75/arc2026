#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_signal_rich_ttt_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_signal_rich_ttt_20260810}"
SESSION=drm_w2048_signal_rich_ttt_20260810
LOG="$BASE/run_logs/drm_w2048_signal_rich_ttt_20260810.log"
POLL_SECONDS="${DRM_MONITOR_POLL_SECONDS:-60}"
RESTART_SECONDS="${DRM_MONITOR_RESTART_SECONDS:-300}"

mkdir -p "$BASE/run_logs"
while ! test -f "$RUN_ROOT/SIGNAL_RICH_TTT_COMPLETE"; do
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-session -d -s "$SESSION" \
      "cd $ROOT && while true; do bash scripts/run_gh200_w2048_signal_rich_ttt.sh && exit 0; rc=\$?; echo [\$(date -Is)] watchdog_restart rc=\$rc; sleep $RESTART_SECONDS; done >> $LOG 2>&1"
    echo "[$(date -Is)] relaunched signal-rich TTT session"
  fi
  sleep "$POLL_SECONDS"
done

echo "[$(date -Is)] signal-rich TTT terminal marker present; monitor exiting"
