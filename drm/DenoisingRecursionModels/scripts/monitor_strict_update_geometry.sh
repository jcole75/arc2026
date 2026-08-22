#!/usr/bin/env bash
set -euo pipefail

# CPU-only matched-update audit. Delay it until all decoded-exact GPU
# evaluations finish so checkpoint reads cannot contend with AIRV.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_strict_exact_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_decoded_exact_grpo_replication_20260811}"
SOURCE="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808/ttt/input_denoising_lite_annealed_aux/step_6250"

while ! test -f "$RUN/DECODED_EXACT_GPU_EVALUATIONS_COMPLETE"; do
  sleep 30
done

for step in 25 125; do
  "$PY" "$ROOT/scripts/compare_checkpoint_update_geometry.py" \
    --source "$SOURCE" \
    --treatment "$RUN/arms/decoded_exact/step_$step" \
    --control "$RUN/arms/legacy_content_only/step_$step" \
    --expected-source-step 6250 --expected-end-step "$step" \
    --skip-sha256 \
    --output "$RUN/analysis/decoded_vs_legacy_update_geometry_step$step.json" \
    >/dev/null
done
touch "$RUN/UPDATE_GEOMETRY_COMPLETE"
