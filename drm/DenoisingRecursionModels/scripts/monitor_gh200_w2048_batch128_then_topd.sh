#!/usr/bin/env bash
set -euo pipefail

# The initial live capacity screen began before batch 128 was added. Preserve
# its active batch-768 arm, then rerun the idempotent launcher so only the
# missing batch-128 point executes and the final summary selects across all
# six sizes. Hand the GPU directly to TOPD afterward.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
SCREEN_ROOT="$BASE/repo_w2048_conjoint50k_20260808"
TOPD_ROOT="$BASE/repo_w2048_topd_transfer_20260810"
RUN="$BASE/runs/drm_w2048_inference_batch_screen_20260810"
CURRENT_SESSION="drm_w2048_noaux_then_batch_screen_20260810"

while ! test -f "$RUN/INFERENCE_BATCH_SCREEN_COMPLETE"; do
  echo "[$(date -Is)] waiting for active upward batch screen"
  sleep 5
done
while tmux has-session -t "$CURRENT_SESSION" 2>/dev/null; do sleep 2; done

rm -f "$RUN/INFERENCE_BATCH_SCREEN_COMPLETE" "$RUN/summary.json"
cd "$SCREEN_ROOT"
bash scripts/run_gh200_w2048_inference_batch_screen.sh
test -s "$RUN/summary.json"
test -f "$RUN/INFERENCE_BATCH_SCREEN_COMPLETE"

cd "$TOPD_ROOT"
exec bash scripts/run_gh200_w2048_topd_transfer.sh
