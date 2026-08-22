#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_revocable_scheduler_rl_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_revocable_scheduler_rl_20260809}"
LOG="$BASE/run_logs/drm_w2048_revocable_scheduler_rl_20260809.log"
SESSION=drm_w2048_revocable_scheduler_rl_20260809
MARKER="$RUN_ROOT/REVOCABLE_SCHEDULER_RL_COMPLETE"
POLL_SECONDS="${DRM_MONITOR_POLL_SECONDS:-60}"
RESTART_SECONDS="${DRM_MONITOR_RESTART_SECONDS:-300}"

mkdir -p "$BASE/run_logs"
while ! test -f "$MARKER"; do
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    test -s "$ROOT/scripts/run_gh200_w2048_revocable_scheduler_rl.sh" || {
      echo "[$(date -Is)] scheduler launcher missing: $ROOT" >&2
      exit 1
    }
    tmux new-session -d -s "$SESSION" \
      "cd '$ROOT' && while true; do bash scripts/run_gh200_w2048_revocable_scheduler_rl.sh && exit 0; rc=\$?; echo [\$(date -Is)] scheduler_watchdog_restart rc=\$rc; sleep '$RESTART_SECONDS'; done >> '$LOG' 2>&1"
    echo "[$(date -Is)] relaunched scheduler queue session=$SESSION"
  fi
  sleep "$POLL_SECONDS"
done

echo "[$(date -Is)] revocable scheduler terminal marker present; monitor exiting"
