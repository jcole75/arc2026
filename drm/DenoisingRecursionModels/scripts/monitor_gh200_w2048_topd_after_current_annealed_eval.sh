#!/usr/bin/env bash
set -euo pipefail

# Preserve the one AIRV-128 evaluation that was already active when recurring
# evaluation was reduced to dev50.  Start TOPD only after that exact artifact
# is complete and the GH200 has released its CUDA context.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
TOPD_ROOT="${DRM_TOPD_ROOT:-$BASE/repo_w2048_topd_transfer_20260810}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
TOPD_RUN="${DRM_TOPD_RUN:-$BASE/runs/drm_w2048_conjoint_noaux_topd_source_teacher_20260810}"
ANNEALED_METRICS="$FULL_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv128/step_6250/metrics.json"

while ! test -s "$ANNEALED_METRICS"; do
  echo "[$(date -Is)] waiting for the already-running annealed AIRV-128 evaluation"
  sleep 30
done

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] annealed metrics exist; waiting for the active CUDA process to exit"
  sleep 10
done

test ! -f "$TOPD_RUN/TOPD_TRANSFER_COMPLETE" || exit 0
cd "$TOPD_ROOT"
exec bash scripts/run_gh200_w2048_topd_transfer.sh
