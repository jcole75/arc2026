#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jcole75/arc2026/drm/DenoisingRecursionModels
RUN=/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2
OLD_SESSION=w1280_projected_best_0822
FIXED_SESSION=w1280_projected_g1_auto600_0822
OLD_PATTERN='[g]1_s600_total18000/output'

echo "[$(date -Is)] preserving active g15; waiting to reject queued fixed-epoch g1x600"
while tmux has-session -t "$OLD_SESSION" 2>/dev/null; do
  mapfile -t old_pids < <(pgrep -f "$OLD_PATTERN" || true)
  if ((${#old_pids[@]})); then
    echo "[$(date -Is)] stopping invalid fixed-epoch g1x600 workers: ${old_pids[*]}"
    kill -TERM "${old_pids[@]}" 2>/dev/null || true
  fi
  sleep 10
done

echo "[$(date -Is)] projected queue ended; launching exact-step g1x600"
tmux has-session -t "$FIXED_SESSION" 2>/dev/null || tmux new-session -d -s "$FIXED_SESSION" \
  "cd '$ROOT' && env PYTHONPATH=. DRM_RUN_ROOT='$RUN' \
  /home/jcole75/arc2026/.venv/bin/python -u scripts/run_local_w1280_g1_projected_auto600.py \
  2>&1 | tee -a '$RUN/g1_projected_auto600.log'"
