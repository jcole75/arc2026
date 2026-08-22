#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_20260815}"
RUNS="$BASE/runs"
OUTPUT="$RUNS/arc1_support_conditioning_suite_20260815"
POLL_SECONDS="${DRM_QUEUE_POLL_SECONDS:-30}"
DEPENDENCIES=(
  drm_w1280_codet5_edit_factorial_arc1easy24_20260815
  codet5_native_looped_arc1easy24_20260815
  drm_w512_support_codet5_arc1easy24_12k_b64_20260815
  drm_w1280_large_support_encoders_arc1easy24_20260815
)

mkdir -p "$OUTPUT"
exec 9>"$OUTPUT/launcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$(date --iso-8601=seconds)" >"$OUTPUT/QUEUED"
exec > >(tee -a "$OUTPUT/run.log") 2>&1

for dependency in "${DEPENDENCIES[@]}"; do
  echo "[consolidate] waiting for $dependency"
  while [[ ! -s "$RUNS/$dependency/COMPLETE" ]]; do
    if [[ -s "$RUNS/$dependency/FAILED" ]]; then
      printf '%s\n' "dependency failed: $dependency" >"$OUTPUT/FAILED"
      exit 1
    fi
    sleep "$POLL_SECONDS"
  done
done

printf '%s\n' "$(date --iso-8601=seconds)" >"$OUTPUT/STARTED"
cd "$ROOT"
"$BASE/venv/bin/python" scripts/consolidate_arc1_support_experiments.py \
  --runs-root "$RUNS" \
  --output-root "$OUTPUT"
echo "[consolidate] complete: $OUTPUT"
