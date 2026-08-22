#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"

while ! test -f "$RUN_ROOT/CONJOINT_50K_FULL_EVAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for conjoint full-suite result before consensus calibration"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"

candidate_path() {
  local stage="$1" arm="$2" views="$3" step="$4"
  printf '%s/evals/%s/%s/airv%s/step_%s/evaluators/ARC/candidate_diagnostics.json' \
    "$RUN_ROOT" "$stage" "$arm" "$views" "$step"
}

run_calibration() {
  local views="$1" output="$2"
  shift 2
  local args=() spec name stage arm step path
  for spec in "$@"; do
    IFS=: read -r name stage arm step <<<"$spec"
    path="$(candidate_path "$stage" "$arm" "$views" "$step")"
    test -s "$path" || { echo "missing consensus input: $path" >&2; exit 1; }
    args+=(--arm "$name=$path")
  done
  "$PY" scripts/analyze_airv_consensus_calibration.py \
    "${args[@]}" --output "$output"
}

run_calibration 32 "$RUN_ROOT/consensus_calibration_airv32.json" \
  source_ttt0:zero_shot:source:1600000 \
  control_ttt0:zero_shot:matched_control:1650000 \
  conjoint_ttt0:zero_shot:input_denoising_lite:1650000 \
  source_post_ttt:post_ttt:source:6250 \
  control_post_ttt:post_ttt:matched_control:6250 \
  conjoint_clean_post_ttt:post_ttt:input_denoising_lite_no_aux:6250 \
  conjoint_annealed_post_ttt:post_ttt:input_denoising_lite_annealed_aux:6250 \
  conjoint_fixed_post_ttt:post_ttt:input_denoising_lite_continued_aux:6250

if "$PY" - "$RUN_ROOT/airv128_decision.json" <<'PY_CONFIRM'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1]))['run_confirmation'] else 1)
PY_CONFIRM
then
  run_calibration 128 "$RUN_ROOT/consensus_calibration_airv128.json" \
    control_post_ttt:post_ttt:matched_control:6250 \
    conjoint_clean_post_ttt:post_ttt:input_denoising_lite_no_aux:6250 \
    conjoint_annealed_post_ttt:post_ttt:input_denoising_lite_annealed_aux:6250 \
    conjoint_fixed_post_ttt:post_ttt:input_denoising_lite_continued_aux:6250

  CONTROL32="$(candidate_path post_ttt matched_control 32 6250)"
  CONTROL128="$(candidate_path post_ttt matched_control 128 6250)"
  CLEAN32="$(candidate_path post_ttt input_denoising_lite_no_aux 32 6250)"
  CLEAN128="$(candidate_path post_ttt input_denoising_lite_no_aux 128 6250)"
  ANNEALED32="$(candidate_path post_ttt input_denoising_lite_annealed_aux 32 6250)"
  ANNEALED128="$(candidate_path post_ttt input_denoising_lite_annealed_aux 128 6250)"
  FIXED32="$(candidate_path post_ttt input_denoising_lite_continued_aux 32 6250)"
  FIXED128="$(candidate_path post_ttt input_denoising_lite_continued_aux 128 6250)"
  for path in "$CONTROL32" "$CONTROL128" "$CLEAN32" "$CLEAN128" \
    "$ANNEALED32" "$ANNEALED128" "$FIXED32" "$FIXED128"; do
    test -s "$path" || { echo "missing cross-budget consensus input: $path" >&2; exit 1; }
  done
  "$PY" scripts/analyze_airv_consensus_calibration.py \
    --arm "control32=$CONTROL32" --arm "control128=$CONTROL128" \
    --arm "clean32=$CLEAN32" --arm "clean128=$CLEAN128" \
    --arm "annealed32=$ANNEALED32" --arm "annealed128=$ANNEALED128" \
    --arm "fixed32=$FIXED32" --arm "fixed128=$FIXED128" \
    --pair control=control32,control128 \
    --pair conjoint_clean=clean32,clean128 \
    --pair conjoint_annealed=annealed32,annealed128 \
    --pair conjoint_fixed=fixed32,fixed128 \
    --output "$RUN_ROOT/consensus_calibration_cross_budget.json"
fi

touch "$RUN_ROOT/CONSENSUS_CALIBRATION_COMPLETE"
echo "[$(date -Is)] label-informed AIRV consensus calibration complete"
