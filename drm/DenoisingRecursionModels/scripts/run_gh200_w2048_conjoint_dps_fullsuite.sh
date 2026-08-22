#!/usr/bin/env bash
set -euo pipefail

# Current-source, full-suite DACA/DPS transfer. Reuse the matched scalar arm
# from the conjoint factorial and train only the DPS treatment, avoiding the
# old holdout30 checkpoint sweep and its query-label checkpoint selection.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_srpo_reset_diagnostic_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
DPR_RL_RUN="${DRM_DPR_RL_RUN:-$BASE/runs/drm_w2048_conjoint50k_dpr_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_dps_fullsuite_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL32="${DRM_EVAL32:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
EVAL128="${DRM_EVAL128:-$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$DPR_RL_RUN/DPR_RL_TERMINAL"; do
  echo "[$(date -Is)] waiting for conditional DPR terminal marker"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" || {
  echo "missing factorial completion marker" >&2; exit 1;
}
for path in "$FACTORIAL_RUN/selected_sources.json" \
  "$FACTORIAL_RUN/arms/input_denoising_lite_annealed_aux/step_$RL_STEP" \
  "$FACTORIAL_RUN/evals/input_denoising_lite_annealed_aux/airv32/step_$RL_STEP/metrics.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing full-suite DPS input: $path" >&2; exit 1; }
done

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCE'
import json,shlex,sys
rows={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
assert set(rows)=={'matched_control','input_denoising_lite_annealed_aux'}
row=rows['input_denoising_lite_annealed_aux']
print('SOURCE='+shlex.quote(row['checkpoint']))
print('SOURCE_CONFIG='+shlex.quote(row['source_config']))
print('SOURCE_SHA='+shlex.quote(row['checkpoint_sha256']))
print('SOURCE_CONFIG_SHA='+shlex.quote(row['source_config_sha256']))
PY_SOURCE
)"

"$PY" - "$FACTORIAL_RUN/selected_sources.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" <<'PY_PROVENANCE'
import json,sys
selected,train,eval32=map(lambda p:json.load(open(p)),sys.argv[1:])
assert selected['source_selection_uses_query_labels'] is False
expected={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['num_aug']==0 and train['task_groups']==expected
assert eval32['num_aug']==32 and eval32['task_groups']==expected
PY_PROVENANCE

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'denoising_progress'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_conjoint_dps_fullsuite.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2605.16342
design=matched scalar generalized GRPO versus DACA DPS modulation
source=$SOURCE
source_sha256=$SOURCE_SHA
source_selection=query-label-free annealed-conjoint post-TTT source
scalar_control=$FACTORIAL_RUN/arms/input_denoising_lite_annealed_aux/step_$RL_STEP
training_split=758 official support pairs with dynamic online complete augmentation
query_split=272 official outputs used only for fixed full-suite AIRV evaluation
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
gradient_boundaries=4
denoising_progress_coefficient=0.1
denoising_progress_mapping=per-boundary complete-action modulation for nonmonotonic DRM remasking
checkpoint_selection=none; fixed step 125
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
primary_metric=ARC-AGI-2 full120 pass@2 treatment minus matched scalar control
airv128_gate=query-label-informed screen if combined or ARC-2 pass@2/pass@32 improves
inference_input_denoising=false
conjoint_rl_sft_input_corruption=false
conjoint_rl_sft_auxiliary_weight=0
EOF

validate_checkpoint() {
  local checkpoint="$RUN_ROOT/arm/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$RUN_ROOT/arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" "$SOURCE" \
    "$SOURCE_SHA" "$SOURCE_CONFIG" "$SOURCE_CONFIG_SHA" <<'PY_CHECKPOINT'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,source_sha,config,config_sha=sys.argv[1:]
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(16<<20),b''): h.update(block)
 return h.hexdigest()
assert sha(source)==source_sha and sha(config)==config_sha
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source and m['source_config']==config
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert int(m['steps'])==125 and int(m['gradient_boundaries'])==4
assert float(m['denoising_progress_coef'])==0.1
assert int(m['group_size'])==4 and int(m['augmentation_views'])==2
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==125 and int(p['total_steps'])==125
PY_CHECKPOINT
}

if ! validate_checkpoint 2>/dev/null; then
  test ! -e "$RUN_ROOT/arm/rl_run.json" || {
    echo "refusing incomplete full-suite DPS arm" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name "$(basename "$RUN_ROOT")_dps01" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1 --generalization-advantage-coef 1 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --denoising-progress-coef 0.1 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
fi
validate_checkpoint

metrics_valid() {
  local metrics="$1" checkpoint="$2" views="$3"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$views" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1]); x=json.loads(p.read_text()); views=int(sys.argv[3])
assert x['checkpoint']==sys.argv[2] and int(x['step'])==125
m=x['metrics']
for group in ('arc15_hard100','arc2_full120'):
 for k in (1,2,5,10,views): assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
queries=json.loads((p.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(queries)==272
assert Counter(q['task_group'] for q in queries)=={'arc15_hard100':100,'arc2_full120':172}
assert len({q['task_name'] for q in queries})==220
PY_METRICS
}

evaluate_one() {
  local label="$1" views="$2" checkpoint="$3"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$label/airv$views"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views" 2>/dev/null; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
      "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$views"
}

SCALAR="$FACTORIAL_RUN/arms/input_denoising_lite_annealed_aux/step_$RL_STEP"
TREATMENT="$RUN_ROOT/arm/step_$RL_STEP"
evaluate_one dps01 32 "$TREATMENT"

"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$FACTORIAL_RUN/evals/input_denoising_lite_annealed_aux/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
  --treatment "$RUN_ROOT/evals/dps01/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN_ROOT/scalar_vs_dps_airv32.json" --paired-samples 10000 \
  --seed "$EVAL_SEED"

"$PY" - "$RUN_ROOT" "$FACTORIAL_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,factorial=map(Path,sys.argv[1:])
def row(name,path):
 x=json.load(open(path)); m=x['metrics']
 return {'arm':name,'checkpoint':x['checkpoint'],'cell_accuracy':m['all']['accuracy'],
  **{f'{g}/pass@{k}':m[f'ARC/{g}/pass@{k}'] for g in ('arc15_hard100','arc2_full120') for k in (1,2,5,10,32)}}
control=row('scalar_control',factorial/'evals/input_denoising_lite_annealed_aux/airv32/step_125/metrics.json')
treatment=row('dps01',root/'evals/dps01/airv32/step_125/metrics.json')
keys=('arc15_hard100/pass@2','arc2_full120/pass@2','arc15_hard100/pass@32','arc2_full120/pass@32','cell_accuracy')
delta={key:treatment[key]-control[key] for key in keys}
gate=(delta['arc2_full120/pass@2']>0 or delta['arc2_full120/pass@32']>0 or
      (delta['arc15_hard100/pass@2']+delta['arc2_full120/pass@2'])>0)
summary={'format_version':1,'status':'airv32_complete',
 'design':'matched annealed-conjoint scalar GRPO versus DPS coefficient 0.1',
 'checkpoint_selection':'fixed step 125; none from query labels',
 'rows':[control,treatment],'delta':delta,'airv128_gate_passed':gate,
 'airv128_gate_is_query_label_informed_screen':True}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

RUN128="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["airv128_gate_passed"] else "false")' "$RUN_ROOT/summary.json")"
if test "$RUN128" = true; then
  evaluate_one scalar_control 128 "$SCALAR"
  evaluate_one dps01 128 "$TREATMENT"
fi

touch "$RUN_ROOT/DPS_FULLSUITE_TERMINAL"
echo "[$(date -Is)] full-suite matched DPS experiment complete"
