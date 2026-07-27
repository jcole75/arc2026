#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_SESSION="${DRM_UPSTREAM_SESSION:-codet5_arc2_rl100_two_repeats_20260725}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"

while [[ ! -s "$SOURCE_ROOT/all_config.yaml" ]] || \
      (( $(stat -c %s "$SOURCE_ROOT/step_300000" 2>/dev/null || echo 0) < 1200000000 )); do
  echo "[drm-queue] $(date -Is) waiting for complete step-300k transfer"
  sleep 30
done

while tmux has-session -t "$UPSTREAM_SESSION" 2>/dev/null; do
  echo "[drm-queue] $(date -Is) waiting for $UPSTREAM_SESSION"
  sleep 30
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; do
  echo "[drm-queue] $(date -Is) waiting for local GPU"
  sleep 30
done
exec bash "$ROOT/scripts/run_local_w2048_arc2_ttt500_generalized_rl100_repeats.sh"
