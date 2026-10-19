#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_public15_untimed_nostep_ctx256_queue_20260921
mkdir "$ROOT"
for arm in checkpoint_48 base checkpoint_12 checkpoint_19 checkpoint_34; do
  printf '%s\n' "$arm" > "$ROOT/CURRENT_ARM"
  flock /lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1/gpu.lock true
  /tmp/launch_gh200_rlvr_${arm}_public15_untimed_nostep_ctx256_20260921.sh > "$ROOT/$arm.log" 2>&1
done
date -u +%FT%TZ > "$ROOT/TERMINAL"
