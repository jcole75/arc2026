#!/usr/bin/env bash
set -euo pipefail

# RLDF-inspired recurrent-state replay on the current annealed-conjoint source.
# The paper uses 16 sampled timesteps and threshold 0.2; the released Drift
# configs currently use four and 0.6. DRM holds four replay boundaries fixed
# and tests both thresholds against a weighted-boundary sampled-action control.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint_rldf_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
DPS_RUN="${DRM_DPS_RUN:-$BASE/runs/drm_w2048_conjoint50k_dps_fullsuite_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_rldf_fullsuite_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL32="${DRM_EVAL32:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
EVAL128="${DRM_EVAL128:-$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192
ARMS=(weighted_action rldf_threshold02 rldf_threshold06)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$DPS_RUN/DPS_FULLSUITE_TERMINAL"; do
  echo "[$(date -Is)] waiting for current full-suite DPS terminal marker"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" \
  "$FACTORIAL_RUN/selected_sources.json" \
  "$FACTORIAL_RUN/arms/input_denoising_lite_annealed_aux/step_$RL_STEP" \
  "$FACTORIAL_RUN/evals/input_denoising_lite_annealed_aux/airv32/step_$RL_STEP/metrics.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing RLDF input: $path" >&2; exit 1; }
done

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCE'
import json,shlex,sys
rows={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
row=rows['input_denoising_lite_annealed_aux']
print('SOURCE='+shlex.quote(row['checkpoint']))
print('SOURCE_CONFIG='+shlex.quote(row['source_config']))
print('SOURCE_SHA='+shlex.quote(row['checkpoint_sha256']))
print('SOURCE_CONFIG_SHA='+shlex.quote(row['source_config_sha256']))
PY_SOURCE
)"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'rldf'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_conjoint_rldf_fullsuite.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2605.25638
released_code=https://github.com/ant-research/Drift/commit/7abd99b79f20175aff3f5082501eb5b43333bad9
design=weighted-boundary sampled-action control versus clipped final-clean recurrent-state replay at paper/released thresholds
source=$SOURCE
source_sha256=$SOURCE_SHA
source_config=$SOURCE_CONFIG
source_config_sha256=$SOURCE_CONFIG_SHA
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
launcher_sha256=$(sha256sum "$ROOT/scripts/run_gh200_w2048_conjoint_rldf_fullsuite.sh" | awk '{print $1}')
source_selection=query-label-free annealed-conjoint post-TTT source
training_split=758 official support pairs with dynamic online complete augmentation
query_split=272 official outputs used only for fixed full-suite AIRV evaluation
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
gradient_boundaries=4
boundary_sampling=batch-shared Gumbel-top-k without replacement over sampled-action surprisal
sampling_temperature=1.0
paper_training_timesteps=16
drm_retained_boundaries=4
paper_probability_threshold=0.2
released_config_probability_threshold=0.6
final_clean_target=sampled rollout grid from exact recorded DRM recurrent state
position_policy=retain matched sampled Plackett-Luce REINFORCE term
paper_fidelity=RLDF-inspired nonmonotonic DRM adaptation; not masked-CTMC exact
checkpoint_selection=none; fixed step 125
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
primary_metric=ARC-AGI-2 full120 pass@2 versus both matched controls
airv128_gate=query-label-informed if a replay treatment improves ARC2 or combined pass@2/pass@32
EOF

validate_checkpoint() {
  local arm="$1" coef="$2" threshold="$3"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" "$SOURCE" \
    "$SOURCE_SHA" "$SOURCE_CONFIG" "$SOURCE_CONFIG_SHA" "$coef" "$threshold" <<'PY_CHECKPOINT'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,source_sha,source_config,source_config_sha,coef,threshold=sys.argv[1:]
m=json.load(open(metadata_path)); p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert m['load_checkpoint']==source
assert m['source_config']==source_config
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert int(m['steps'])==125 and int(p['step'])==125 and int(p['total_steps'])==125
assert m['gradient_boundary_selection']=='rldf_weighted'
assert float(m['rldf_sampling_temperature'])==1.0
assert float(m['rldf_coef'])==float(coef)
assert float(m['rldf_probability_threshold'])==float(threshold)
assert m['rldf_target']=='sampled_final_clean_grid_from_recorded_recurrent_state'
assert m['rldf_paper_fidelity'].startswith('inspired_')
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(8<<20),b''): h.update(block)
assert h.hexdigest()==source_sha
h=hashlib.sha256()
with open(source_config,'rb') as f:
    for block in iter(lambda:f.read(1<<20),b''): h.update(block)
assert h.hexdigest()==source_config_sha
PY_CHECKPOINT
}

train_arm() {
  local arm="$1" coef="$2" threshold="$3"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$coef" "$threshold" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete RLDF arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete RLDF arm: $out" >&2; exit 1;
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1.0 --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --gradient-boundaries 4 --gradient-boundary-selection rldf_weighted \
      --rldf-sampling-temperature 1.0 --rldf-coef "$coef" \
      --rldf-probability-threshold "$threshold" \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --checkpoint-interval "$RL_STEP" --checkpoint-keep 1 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
  validate_checkpoint "$arm" "$coef" "$threshold"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
path=Path(sys.argv[1]); x=json.loads(path.read_text()); views=int(sys.argv[4])
assert x['checkpoint']==sys.argv[2] and int(x['step'])==int(sys.argv[3]); m=x['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,views): assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
d=json.loads((path.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())
assert len(d['queries'])==272
assert Counter(q['task_group'] for q in d['queries'])=={'arc15_hard100':100,'arc2_full120':172}
PY_METRICS
}

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3" views="$4"
  local out="$RUN_ROOT/evals/$label/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views" 2>/dev/null; then
    echo "[$(date -Is)] reusing RLDF eval=$label AIRV-$views"
    return
  fi
  mkdir -p "$out"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then
  echo "[$(date -Is)] RLDF full-suite preflight complete"
  exit 0
fi

train_arm weighted_action 0.0 0.2
train_arm rldf_threshold02 1.0 0.2
train_arm rldf_threshold06 1.0 0.6

"$PY" - "$RUN_ROOT" <<'PY_TRAINING_DIAGNOSTICS'
import json,math,sys
from pathlib import Path
root=Path(sys.argv[1]); result={'arms':{}}
keys=(
 'rl/reward','rl/exact','rl/cell_accuracy','rl/boundary_step_mean',
 'rl/boundary_selection_surprisal','rl/rldf_active_row_fraction',
 'rl/rldf_active_token_fraction','rl/rldf_probability_retained_fraction',
 'rl/rldf_current_action_fallback_fraction',
 'rl/rldf_emergency_fallback_fraction','train/grad_norm',
)
for arm in ('weighted_action','rldf_threshold02','rldf_threshold06'):
    path=root/f'arms/{arm}/training_metrics.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows)==125 and int(rows[-1]['step'])==125
    summary={'steps':len(rows),'last_step':int(rows[-1]['step'])}
    for key in keys:
        values=[float(row[key]) for row in rows]
        assert all(math.isfinite(value) for value in values), (arm,key)
        summary[key]={'mean':sum(values)/len(values),'early20':sum(values[:20])/20,
                      'late20':sum(values[-20:])/20,'last':values[-1]}
    result['arms'][arm]=summary
(root/'training_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY_TRAINING_DIAGNOSTICS

for arm in "${ARMS[@]}"; do
  evaluate_one "$arm" "$RUN_ROOT/arms/$arm/step_$RL_STEP" "$RL_STEP" 32
done

"$PY" - "$RUN_ROOT" "$FACTORIAL_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,factorial=map(Path,sys.argv[1:]); rows=[]
inputs={
 'scalar_uniform':factorial/'evals/input_denoising_lite_annealed_aux/airv32/step_125/metrics.json',
 **{arm:root/f'evals/{arm}/airv32/step_125/metrics.json' for arm in
    ('weighted_action','rldf_threshold02','rldf_threshold06')},
}
for arm,path in inputs.items():
    x=json.loads(path.read_text()); m=x['metrics']; row={'arm':arm,'checkpoint':x['checkpoint']}
    for group in ('arc15_hard100','arc2_full120'):
        for k in (1,2,5,10,32): row[f'{group}/pass@{k}']=float(m[f'ARC/{group}/pass@{k}'])
    for k in (1,2,5,10,32): row[f'combined/pass@{k}']=float(m[f'ARC/pass@{k}'])
    row['cell_accuracy']=float(m['all']['accuracy']); rows.append(row)
by={r['arm']:r for r in rows}; controls=[by['scalar_uniform'],by['weighted_action']]
def key(r): return (r['arc2_full120/pass@2'],r['arc2_full120/pass@32'],
                    r['combined/pass@2'],r['arc15_hard100/pass@2'],r['cell_accuracy'])
winner=max((by['rldf_threshold02'],by['rldf_threshold06']),key=key)
gate_metrics=('arc2_full120/pass@2','arc2_full120/pass@32','combined/pass@2','combined/pass@32')
improvements={metric:winner[metric]-max(c[metric] for c in controls) for metric in gate_metrics}
gate=any(delta>0 for delta in improvements.values())
summary={'selection_uses_query_labels':True,'deployable_selection':False,'rows':rows,
 'treatment_winner':winner,'airv128_gate':gate,'gate_improvements':improvements,
 'interpretation':'fixed-step algorithm screen; no checkpoint milestone selection'}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'airv128_decision.json').write_text(json.dumps({'run':gate,'winner':winner,'improvements':improvements},indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

eval "$("$PY" - "$RUN_ROOT/airv128_decision.json" <<'PY_DECISION'
import json,shlex,sys
x=json.load(open(sys.argv[1])); print('RUN_128='+('1' if x['run'] else '0'))
print('WIN_ARM='+shlex.quote(x['winner']['arm']))
print('WIN_CHECKPOINT='+shlex.quote(x['winner']['checkpoint']))
PY_DECISION
)"

if test "$RUN_128" = 1; then
  evaluate_one scalar_uniform \
    "$FACTORIAL_RUN/arms/input_denoising_lite_annealed_aux/step_$RL_STEP" \
    "$RL_STEP" 128
  evaluate_one weighted_action "$RUN_ROOT/arms/weighted_action/step_$RL_STEP" \
    "$RL_STEP" 128
  evaluate_one "$WIN_ARM" "$WIN_CHECKPOINT" "$RL_STEP" 128
else
  touch "$RUN_ROOT/AIRV128_SKIPPED"
fi

touch "$RUN_ROOT/RLDF_FULLSUITE_COMPLETE" "$RUN_ROOT/RLDF_FULLSUITE_TERMINAL"
echo "[$(date -Is)] RLDF full-suite screen complete AIRV128=$RUN_128 winner=$WIN_ARM"
