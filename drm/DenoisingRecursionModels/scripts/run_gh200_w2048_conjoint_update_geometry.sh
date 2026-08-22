#!/usr/bin/env bash
set -euo pipefail

# CPU-only matched parameter-update analysis at the completed 50k endpoint.
# This may overlap GPU evaluation, but is constrained to four low-priority CPU
# cores and never initializes CUDA.

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRETRAIN_RUN="${DRM_PRETRAIN_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000}"
TREATMENT="${DRM_TREATMENT_CHECKPOINT:-$CHECKPOINT_ROOT/input_denoising_lite/step_1650000}"
CONTROL="${DRM_CONTROL_CHECKPOINT:-$CHECKPOINT_ROOT/matched_control/step_1650000}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_update_geometry_20260809}"
OUTPUT="$RUN_ROOT/common_step1650000.json"

test -x "$PY"
test -s "$ROOT/scripts/compare_checkpoint_update_geometry.py"
mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/endpoint_launcher.lock"
flock -n 9 || { echo "another endpoint-geometry launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/endpoint_launcher.log") 2>&1

while ! test -f "$PRETRAIN_RUN/CONJOINT_50K_PRETRAIN_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched 50k pretraining completion"
  sleep 60
done
for path in "$SOURCE" "$TREATMENT" "$CONTROL"; do
  test -s "$path" || { echo "missing checkpoint: $path" >&2; exit 1; }
done

if ! test -s "$OUTPUT"; then
  cd "$ROOT"
  export PYTHONPATH="$ROOT"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 15 taskset -c 0-3 \
    "$PY" -u scripts/compare_checkpoint_update_geometry.py \
      --source "$SOURCE" \
      --treatment "$TREATMENT" \
      --control "$CONTROL" \
      --output "$OUTPUT" \
      --group-depth 4 \
      --expected-source-step 1600000 \
      --expected-end-step 1650000
fi

"$PY" - "$OUTPUT" <<'PY_VALIDATE'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert payload["source"]["step"] == 1_600_000
assert payload["treatment"]["step"] == 1_650_000
assert payload["control"]["step"] == 1_650_000
assert payload["treatment_only_tensor_count"] == 28
assert payload["control_only_tensor_count"] == 0
assert payload["source_missing_control_count"] == 0
assert payload["source_missing_treatment_count"] == 0
assert payload["checkpoint_sha256"] is not None
PY_VALIDATE

touch "$RUN_ROOT/CONJOINT_UPDATE_GEOMETRY_1650K_COMPLETE"
echo "[$(date -Is)] matched 50k endpoint update geometry complete"
