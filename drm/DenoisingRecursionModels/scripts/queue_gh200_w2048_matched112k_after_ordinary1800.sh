#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"
PREDECESSOR="$BASE/runs/drm_w2048_ordinary1800_full100k_control_20260813"
RUN="$BASE/runs/drm_w2048_step1800k_matched_w1280_112k_20260813"

mkdir -p "$RUN"
exec > >(tee -a "$RUN/queue.log") 2>&1
echo "[$(date -Is)] waiting behind ordinary-1.8M full100k control"
while ! test -f "$PREDECESSOR/COMPLETE"; do
  if test -f "$PREDECESSOR/BLOCKED"; then
    echo "predecessor blocked; refusing to steal its GPU" >&2
    exit 1
  fi
  sleep 30
done
test -s "$PREDECESSOR/summary.json"
echo "[$(date -Is)] predecessor complete; starting matched W2048 112k evaluation"
cd "$ROOT"
exec bash scripts/run_gh200_w2048_step1800k_matched_w1280_112k.sh
