#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_AUDIT_ROOT:-$BASE/repo_w2048_conjoint50k_eval_anneal_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CHECKPOINTS="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
RUN_ROOT="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808"
STEPS=(1605000 1610000 1615000 1620000 1625000 1630000 1635000 1640000 1645000 1650000)

cd "$ROOT"
export PYTHONPATH="$ROOT"

audit_one() {
  local arm="$1"
  local step="$2"
  local checkpoint="$CHECKPOINTS/$arm/step_$step"
  local out="$RUN_ROOT/$arm/checkpoint_audits/step_$step.json"
  if test -s "$out" && "$PY" - "$out" "$arm" "$step" <<'PY_REPORT_VALID'
import json,sys
x=json.load(open(sys.argv[1])); arm=sys.argv[2]; step=int(sys.argv[3])
assert x['status']=='pass' and int(x['step'])==step
assert int(x['total_steps'])==1650000
assert any(int(value)>0 for value in x['populated_optimizer_state_counts'])
if arm=='input_denoising_lite':
    assert x['required_model_key_fragment']=='input_denoiser'
    assert int(x['required_model_key_count'])==28
else:
    assert x.get('forbidden_model_key_fragment')=='input_denoiser'
    assert int(x.get('forbidden_model_key_count',-1))==0
PY_REPORT_VALID
  then
    return
  fi
  while ! test -s "$checkpoint"; do sleep 60; done
  local first_size second_size
  while true; do
    first_size="$(stat -c %s "$checkpoint")"
    sleep 10
    second_size="$(stat -c %s "$checkpoint")"
    test "$first_size" = "$second_size" && break
  done
  mkdir -p "$(dirname "$out")"
  local extra=()
  if test "$arm" = input_denoising_lite; then
    extra=(--required-model-key-fragment input_denoiser \
      --expected-required-key-count 28)
  else
    extra=(--forbidden-model-key-fragment input_denoiser)
  fi
  local temporary="$out.tmp" attempt audited=false
  for attempt in 1 2 3 4 5; do
    rm -f "$temporary"
    if "$PY" scripts/audit_pretrain_checkpoint.py "$checkpoint" \
      --expected-step "$step" --expected-total-steps 1650000 \
      --require-optimizer-state --skip-sha256 "${extra[@]}" \
      --output "$temporary"; then
      mv "$temporary" "$out"
      audited=true
      break
    fi
    echo "[$(date -Is)] checkpoint audit retry arm=$arm step=$step attempt=$attempt"
    sleep 30
  done
  test "$audited" = true && test -s "$out"
  echo "[$(date -Is)] audited arm=$arm step=$step"
}

for arm in input_denoising_lite matched_control; do
  for step in "${STEPS[@]}"; do audit_one "$arm" "$step"; done
done

touch "$RUN_ROOT/CHECKPOINT_AUDITS_COMPLETE"
echo "[$(date -Is)] all conjoint checkpoint audits complete"
