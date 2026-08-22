#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PREDECESSOR="$BASE/runs/drm_w2048_step1800k_full_palette_balanced_112k_20260813"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_vgrpo_variance_20260811}"

while ! test -f "$PREDECESSOR/COMPLETE"; do
  if test -f "$PREDECESSOR/BLOCKED"; then
    echo "full-palette diagnostic blocked; refusing EMA-restart launch" >&2
    exit 1
  fi
  sleep 30
done

cd "$ROOT"
exec bash scripts/run_gh200_w2048_step1800k_ema_restart_stage2_112k.sh
