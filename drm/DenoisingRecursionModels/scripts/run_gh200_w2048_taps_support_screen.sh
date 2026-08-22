#!/usr/bin/env bash
set -euo pipefail

# TAPS support-only screen for both post-TTT sources from the matched conjoint
# study.  Scale zero is an exact RNG/conditioning control.  A single global
# positive scale is frozen across both sources before query metrics are opened.
# Every support arm uses depth 16 x AIRV 8 = 128 model calls per output.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_taps_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_taps_support_screen_20260810}"
SUPPORT_DATA="$BASE/data/adaptive_depth_breadth_support_full220_seed20260810/depth16_views8_aug7"
QUERY_DATA="$BASE/data/adaptive_depth_breadth_query_full220_seed20260810/depth16_views8_aug7"
EVAL_BATCH="${DRM_TAPS_EVAL_BATCH:-192}"
EVAL_SEED="${DRM_TAPS_EVAL_SEED:-20260810}"

mkdir -p "$RUN_ROOT/evals/support" "$RUN_ROOT/evals/query" \
  "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

test -f "$FULL_RUN/CONJOINT_50K_FULL_EVAL_COMPLETE" || {
  echo "full conjoint evaluation is not complete" >&2
  exit 1
}
for path in "$SUPPORT_DATA/eval_suite_manifest.json" \
  "$QUERY_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing TAPS input: $path" >&2; exit 1; }
done

source_checkpoint() {
  case "$1" in
    matched_control) echo "$FULL_RUN/ttt/matched_control/step_6250" ;;
    input_denoising_lite_annealed_aux)
      echo "$FULL_RUN/ttt/input_denoising_lite_annealed_aux/step_6250" ;;
    *) echo "unknown TAPS source arm: $1" >&2; return 1 ;;
  esac
}

source_config() {
  case "$1" in
    matched_control)
      echo cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval ;;
    input_denoising_lite_annealed_aux)
      echo cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval ;;
    *) echo "unknown TAPS source arm: $1" >&2; return 1 ;;
  esac
}

metrics_valid() {
  local metrics="$1" checkpoint="$2" scale="$3"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$scale" <<'PY_VALID'
import json, math, sys
p=json.load(open(sys.argv[1]))
assert p['checkpoint']==sys.argv[2] and int(p['step'])==6250
assert int(p['benchmark']['diffusion_num_inference_steps'])==16
t=p['benchmark']['drm_time_annealed_perturbation_sampling']
assert t['enabled'] is True
assert float(t['maximum_scale'])==float(sys.argv[3])
assert float(t['mixing_coefficient'])==0.9
assert float(t['start_remaining_fraction'])==0.9
assert float(t['end_remaining_fraction'])==0.3
assert t['schedule']=='cosine'
for k in (1,2,4,8): assert math.isfinite(float(p['metrics'][f'ARC/pass@{k}']))
assert math.isfinite(float(p['metrics']['all']['accuracy']))
PY_VALID
}

evaluate_taps() {
  local split="$1" arm="$2" scale="$3" data="$4"
  local checkpoint config tag out metrics
  checkpoint="$(source_checkpoint "$arm")"
  config="$(source_config "$arm")"
  tag="sigma${scale//./p}"
  out="$RUN_ROOT/evals/$split/$arm/$tag"
  metrics="$out/step_6250/metrics.json"
  test -s "$checkpoint" || { echo "missing TAPS checkpoint: $checkpoint" >&2; exit 1; }
  if metrics_valid "$metrics" "$checkpoint" "$scale"; then
    echo "[$(date -Is)] reusing TAPS split=$split arm=$arm scale=$scale"
    return
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] TAPS split=$split arm=$arm scale=$scale depth=16 AIRV=8"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$config" \
      --checkpoint "$checkpoint" --output-dir "$out" --step 6250 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking=false \
      arch.diffusion_inference_running_confidence_remasking=false \
      arch.diffusion_inference_stability_weighted_decoding=false \
      arch.diffusion_inference_tau_budget=false \
      arch.diffusion_inference_bacd=false \
      arch.diffusion_inference_entropy_budget=false \
      arch.diffusion_inference_iddm=false \
      arch.diffusion_inference_time_annealed_perturbation=true \
      arch.diffusion_inference_taps_maximum_scale="$scale" \
      arch.diffusion_inference_taps_mixing_coefficient=0.9 \
      arch.diffusion_inference_taps_start_remaining_fraction=0.9 \
      arch.diffusion_inference_taps_end_remaining_fraction=0.3 \
      arch.diffusion_inference_taps_schedule=cosine \
      "evaluators.0.pass_Ks=[1,2,4,8]"
  metrics_valid "$metrics" "$checkpoint" "$scale"
}

for arm in matched_control input_denoising_lite_annealed_aux; do
  for scale in 0 0.1 0.2 0.3; do
    evaluate_taps support "$arm" "$scale" "$SUPPORT_DATA"
  done
done

# Choose one positive scale across both sources using only support-pair labels.
"$PY" - "$RUN_ROOT" <<'PY_SELECT'
import hashlib, json, sys
from pathlib import Path

root=Path(sys.argv[1])
arms=('matched_control','input_denoising_lite_annealed_aux')
scales=(0.0,0.1,0.2,0.3)
rows=[]
for scale in scales:
    tag='sigma'+format(scale,'g').replace('.','p')
    by_arm={}
    for arm in arms:
        path=root/'evals'/'support'/arm/tag/'step_6250'/'metrics.json'
        m=json.loads(path.read_text())['metrics']
        by_arm[arm]={
            'metrics_path':str(path),
            'pass@1':float(m['ARC/pass@1']),
            'pass@2':float(m['ARC/pass@2']),
            'pass@4':float(m['ARC/pass@4']),
            'pass@8':float(m['ARC/pass@8']),
            'cell_accuracy':float(m['all']['accuracy']),
        }
    rows.append({
        'maximum_scale':scale,
        'by_arm':by_arm,
        'mean_pass@1':sum(x['pass@1'] for x in by_arm.values())/2,
        'mean_pass@2':sum(x['pass@2'] for x in by_arm.values())/2,
        'mean_pass@4':sum(x['pass@4'] for x in by_arm.values())/2,
        'mean_pass@8':sum(x['pass@8'] for x in by_arm.values())/2,
        'mean_cell_accuracy':sum(x['cell_accuracy'] for x in by_arm.values())/2,
    })

baseline=rows[0]
best=max(rows[1:],key=lambda x:(
    x['mean_pass@2'],x['mean_pass@1'],x['mean_pass@4'],x['mean_pass@8'],
    x['mean_cell_accuracy'],-x['maximum_scale'],
))
no_arm_pass8_loss=all(
    best['by_arm'][arm]['pass@8']>=baseline['by_arm'][arm]['pass@8']
    for arm in arms
)
early_gain=(
    best['mean_pass@2']>baseline['mean_pass@2']
    or best['mean_pass@1']>baseline['mean_pass@1']
)
selection={
    'format_version':1,
    'status':'pass',
    'method':'TAPS embedding perturbation with statistical rescale and token-norm projection',
    'selection_split':'official_support_pair_reconstruction',
    'selection_uses_query_labels':False,
    'support_output_count':758,
    'source_arms':list(arms),
    'denoising_steps':16,
    'candidate_views':8,
    'model_calls_per_output':128,
    'mixing_coefficient':0.9,
    'remaining_fraction_window':[0.9,0.3],
    'schedule':'cosine',
    'rows':rows,
    'selected_maximum_scale':best['maximum_scale'],
    'gate':{
        'no_source_arm_support_pass8_loss_vs_scale0':no_arm_pass8_loss,
        'mean_support_pass1_or_pass2_gain_vs_scale0':early_gain,
        'advance_to_query':bool(no_arm_pass8_loss and early_gain),
    },
}
encoded=(json.dumps(selection,indent=2,sort_keys=True)+'\n').encode()
selection['pre_query_selection_sha256']=hashlib.sha256(encoded).hexdigest()
tmp=root/'support_selection.json.tmp'
tmp.write_text(json.dumps(selection,indent=2,sort_keys=True)+'\n')
tmp.replace(root/'support_selection.json')
print(json.dumps(selection,indent=2,sort_keys=True))
PY_SELECT
touch "$RUN_ROOT/SUPPORT_SELECTION_FROZEN"

read -r advance selected_scale < <(
  "$PY" - "$RUN_ROOT/support_selection.json" <<'PY_GATE'
import json,sys
x=json.load(open(sys.argv[1]))
print(str(bool(x['gate']['advance_to_query'])).lower(),x['selected_maximum_scale'])
PY_GATE
)
if test "$advance" = true; then
  for arm in matched_control input_denoising_lite_annealed_aux; do
    evaluate_taps query "$arm" "$selected_scale" "$QUERY_DATA"
  done
fi

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); selection=json.loads((root/'support_selection.json').read_text())
scale=float(selection['selected_maximum_scale'])
tag='sigma'+format(scale,'g').replace('.','p')
query={}
for arm in selection['source_arms']:
    path=root/'evals'/'query'/arm/tag/'step_6250'/'metrics.json'
    query[arm]={
        'evaluated':path.is_file(),
        'metrics_path':str(path) if path.is_file() else None,
        'metrics':json.loads(path.read_text())['metrics'] if path.is_file() else None,
    }
summary={'format_version':1,'status':'pass','support_selection':selection,'query':query}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/TAPS_SUPPORT_SCREEN_COMPLETE"
echo "[$(date -Is)] TAPS support-calibrated screen complete"
