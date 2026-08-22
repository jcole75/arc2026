#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
CONTROL="$BASE/runs/drm_w2048_step1800k_matched_w1280_112k_20260813"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_fullpalette_20260813}"

while ! test -f "$CONTROL/COMPLETE"; do
  if test -f "$CONTROL/BLOCKED"; then
    echo "matched 112k control blocked; refusing full-palette launch" >&2
    exit 1
  fi
  sleep 30
done

cd "$ROOT"
exec bash scripts/run_gh200_w2048_step1800k_full_palette_balanced_112k.sh
