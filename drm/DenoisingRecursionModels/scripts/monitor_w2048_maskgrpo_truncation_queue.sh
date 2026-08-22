#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_maskgrpo_truncation_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_maskgrpo_truncation_rl_20260810}"
SESSION="${DRM_SESSION:-drm_w2048_maskgrpo_truncation_rl_20260810}"
LOG="${DRM_MONITOR_LOG:-$BASE/run_logs/monitor_w2048_maskgrpo_truncation_20260810.log}"
MARKER="$RUN_ROOT/MASKGRPO_TRUNCATION_RL_COMPLETE"

mkdir -p "$(dirname "$LOG")" "$RUN_ROOT"
while ! test -f "$MARKER"; do
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-session -d -s "$SESSION" \
      "cd '$ROOT' && bash scripts/run_gh200_w2048_maskgrpo_truncation_rl.sh >> '$BASE/run_logs/drm_w2048_maskgrpo_truncation_20260810.log' 2>&1"
    echo "[$(date -Is)] relaunched MaskGRPO-truncation session=$SESSION" >> "$LOG"
  fi
  sleep 60
done
echo "[$(date -Is)] MaskGRPO-truncation terminal marker present" >> "$LOG"
