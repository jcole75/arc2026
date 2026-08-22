#!/usr/bin/env bash
set -euo pipefail

# Preserve the currently active full-suite no-aux AIRV-128 result, then retire
# the expensive remaining full-suite sequence and immediately measure a safe
# GH200 inference batch. This monitor intentionally does not create the old
# CONJOINT_50K_FULL_EVAL_COMPLETE marker.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
METRICS="$FULL_RUN/evals/post_ttt/input_denoising_lite_no_aux/airv128/step_6250/metrics.json"
FULL_SESSION="${DRM_FULL_SESSION:-drm_w2048_conjoint50k_full_eval_20260808}"

while ! test -s "$METRICS" || pgrep -f \
  'evaluate_checkpoint.py.*input_denoising_lite_no_aux/airv128' >/dev/null; do
  echo "[$(date -Is)] waiting for active no-aux AIRV-128 to finish"
  sleep 5
done

echo "[$(date -Is)] no-aux AIRV-128 complete; retiring remaining full-suite queue"
tmux kill-session -t "$FULL_SESSION" 2>/dev/null || true

cd "$ROOT"
exec bash scripts/run_gh200_w2048_inference_batch_screen.sh
