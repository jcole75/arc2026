#!/usr/bin/env bash
set -euo pipefail

SESSION="${GROW_SESSION:-drm_w2048_grow_rl_20260809}"
ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_grow_rl_20260809}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_grow_rl_20260809}"
LOG="$BASE/run_logs/drm_w2048_grow_rl_20260809.log"

mkdir -p "$(dirname "$LOG")"
while ! test -f "$RUN_ROOT/GROW_RL_COMPLETE"; do
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-session -d -s "$SESSION" \
      "cd '$ROOT' && bash scripts/run_gh200_w2048_grow_rl.sh 2>&1 | tee -a '$LOG'"
    echo "[$(date -Is)] relaunched $SESSION" >> "$LOG"
  fi
  sleep 60
done
echo "[$(date -Is)] monitor observed GROW_RL_COMPLETE" >> "$LOG"
