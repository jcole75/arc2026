#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
PROJECT_PATH="mindware/arc2026-drm-conjoint-denoising"
START_STEP=1600000
STEPS=(1605000 1610000 1615000 1620000 1625000 1630000 1635000 1640000 1645000 1650000)

source "$BASE/secrets.env" 2>/dev/null || true
mkdir -p "$RUN_ROOT/analysis"

report_one() {
  local arm="$1" step="$2"
  local audit="$RUN_ROOT/$arm/checkpoint_audits/step_$step.json"
  local output="$RUN_ROOT/analysis/${arm}_step${step}_training_health.json"
  local temporary="$output.tmp"
  local run_id="drm-w2048-conjoint50k-${arm}-exactmix-20260809"

  while ! test -s "$audit"; do sleep 60; done
  if test -s "$output" && "$PY" - "$output" "$step" <<'PY_VALID'
import json,sys
x=json.load(open(sys.argv[1]))
assert int(x['latest_step']) == int(sys.argv[2])
assert x['milestones'][-1]['complete'] is True
PY_VALID
  then
    return
  fi

  while true; do
    rm -f "$temporary"
    if "$PY" "$ROOT/scripts/summarize_conjoint_training_history.py" \
      --wandb-run-path "$PROJECT_PATH/$run_id" \
      --output "$temporary" --start-step "$START_STEP" --end-step "$step" \
      --arm "$arm" >/dev/null 2>&1 \
      && "$PY" - "$temporary" "$step" <<'PY_READY'
import json,sys
x=json.load(open(sys.argv[1]))
assert int(x['latest_step']) == int(sys.argv[2])
assert x['milestones'][-1]['complete'] is True
PY_READY
    then
      mv "$temporary" "$output"
      ln -sfn "$(basename "$output")" \
        "$RUN_ROOT/analysis/${arm}_latest_training_health.json"
      echo "[$(date -Is)] summarized arm=$arm through step=$step"
      return
    fi
    echo "[$(date -Is)] waiting for W&B telemetry arm=$arm through step=$step"
    sleep 60
  done
}

compare_one() {
  local step="$1"
  local output="$RUN_ROOT/analysis/common_to${step}_comparison.json"
  if test -s "$output" && "$PY" - "$output" "$step" <<'PY_VALID_COMPARISON'
import json,sys
x=json.load(open(sys.argv[1]))
assert int(x['latest_step']) == int(sys.argv[2])
assert x['treatment_arm'] == 'input_denoising_lite'
assert x['control_arm'] == 'matched_control'
PY_VALID_COMPARISON
  then
    ln -sfn "$(basename "$output")" \
      "$RUN_ROOT/analysis/latest_matched_training_health_comparison.json"
    return
  fi
  "$PY" "$ROOT/scripts/compare_conjoint_training_health.py" \
    --treatment "$RUN_ROOT/analysis/input_denoising_lite_step${step}_training_health.json" \
    --control "$RUN_ROOT/analysis/matched_control_step${step}_training_health.json" \
    --output "$output" >/dev/null
  ln -sfn "$(basename "$output")" \
    "$RUN_ROOT/analysis/latest_matched_training_health_comparison.json"
  echo "[$(date -Is)] compared matched training health through step=$step"
}

# Process both arms at every common checkpoint so a durable paired comparison
# appears as soon as that milestone is available, rather than only at 1.65M.
for step in "${STEPS[@]}"; do
  for arm in input_denoising_lite matched_control; do
    report_one "$arm" "$step"
  done
  compare_one "$step"
done

cp "$RUN_ROOT/analysis/common_to1650000_comparison.json" \
  "$RUN_ROOT/analysis/matched_training_health_comparison.json"

touch "$RUN_ROOT/TRAINING_HEALTH_REPORTS_COMPLETE"
echo "[$(date -Is)] all fixed-window conjoint training-health reports complete"
