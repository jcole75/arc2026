#!/usr/bin/env bash
set -euo pipefail

SESSION=drm_w2048_sdrl_20260809
SCRIPT="${DRM_SCRIPT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_sdrl_20260809/scripts/run_gh200_w2048_sdrl.sh}"
RUN="${DRM_RUN_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_sdrl_20260809}"

while ! test -f "$RUN/SDRL_COMPLETE"; do
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-session -d -s "$SESSION" "bash '$SCRIPT'"
    echo "[$(date -Is)] relaunched $SESSION"
  fi
  sleep 60
done

echo "[$(date -Is)] SD-RL queue complete"
