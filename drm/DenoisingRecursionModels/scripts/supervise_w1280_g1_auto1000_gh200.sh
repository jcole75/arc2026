#!/usr/bin/env bash
set -euo pipefail

BASE=/lambda/nfs/east-3/arc2026-drm
REPO="$BASE/repo_w1280_ttt_scheduler_20260822"
RUN="$BASE/runs/drm_w1280_step1600k_g1_g3_schedule_frontier_20260822_v3_parallel"
OLD_SESSION=w1280_g1_constant_upper_0822
FIXED_SESSION=w1280_g1_auto1000_0822
OLD_PATTERN='[g]1_s1000_total30000_constant6e5_nowarm/output'

echo "[$(date -Is)] waiting to reject the queued fixed-epoch g1x1000 arm"
while tmux has-session -t "$OLD_SESSION" 2>/dev/null; do
  mapfile -t old_pids < <(pgrep -f "$OLD_PATTERN" || true)
  if ((${#old_pids[@]})); then
    echo "[$(date -Is)] stopping invalid fixed-epoch g1x1000 workers: ${old_pids[*]}"
    kill -TERM "${old_pids[@]}" 2>/dev/null || true
  fi
  sleep 10
done

echo "[$(date -Is)] legacy extension session ended; launching exact-step g1x1000"
tmux has-session -t "$FIXED_SESSION" 2>/dev/null || tmux new-session -d -s "$FIXED_SESSION" \
  "cd '$REPO' && env PYTHONPATH=. \
  DRM_PYTHON='$BASE/venv/bin/python' \
  DRM_SOURCE_CHECKPOINT='$BASE/models/w1280_eos1_switchback/step_1600000' \
  DRM_FROZEN_G15_RUN='$BASE/frozen/drm_w1280_holdout30_horizon_explore_20260817/g15_3500' \
  DRM_RUN_ROOT='$RUN' \
  '$BASE/venv/bin/python' -u scripts/run_w1280_g1_auto1000.py \
  2>&1 | tee -a '$RUN/g1_auto1000.log'"
