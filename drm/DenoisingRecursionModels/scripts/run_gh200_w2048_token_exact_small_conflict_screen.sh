#!/usr/bin/env bash
set -euo pipefail

# PXPO-inspired small cell-local credit screen on the matched-control source.
# The separate queue monitor places this launcher after the joined self-reset
# diagnostic, preserving a unique position in the single-GH200 queue. The
# scalar AdamW-125 arm is reused from the conjoint transfer factorial, so every
# new arm changes only token-exact coefficient, gating, or annealing.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_token_exact_small_conflict_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_token_exact_small_conflict_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" || {
  echo "factorial must complete before the token-exact screen" >&2
  exit 1
}

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$FACTORIAL_RUN/selected_sources.json" \
  "$FACTORIAL_RUN/arms/matched_control/step_$RL_STEP" \
  "$FACTORIAL_RUN/evals/matched_control/airv32/step_$RL_STEP/metrics.json" \
  "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing token-exact input: $path" >&2; exit 1; }
done

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCE'
import json,shlex,sys
rows={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
row=rows['matched_control']
print('SOURCE='+shlex.quote(row['checkpoint']))
print('SOURCE_CONFIG='+shlex.quote(row['source_config']))
print('SOURCE_SHA='+shlex.quote(row['checkpoint_sha256']))
PY_SOURCE
)"

"$PY" - "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$FACTORIAL_RUN/arms/matched_control/rl_run.json" "$SOURCE" <<'PY_PROVENANCE'
import json,sys
audit=json.load(open(sys.argv[1])); suite=json.load(open(sys.argv[2]))
scalar=json.load(open(sys.argv[3])); source=sys.argv[4]
assert audit['status']=='pass' and audit['query_labels_loaded_by_adaptation'] is False
assert audit['train_rows']==758 and audit['test_query_rows']==272
assert suite['num_aug']==0
assert suite['task_groups']=={
  'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
  'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert scalar['load_checkpoint']==source
assert scalar['optimizer']=='adamw' and int(scalar['steps'])==125
assert float(scalar['learning_rate'])==1e-6
assert float(scalar['token_exact_coef'])==0.0
PY_PROVENANCE

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'token_exact or local_global_advantage_alignment'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  grep -q token_exact_min_cell_accuracy train_drm_rl.py
  bash -n scripts/run_gh200_w2048_token_exact_small_conflict_screen.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
design=matched scalar generalized GRPO versus small cell-local credit
source=$SOURCE
source_sha256=$SOURCE_SHA
source_selection=query-label-free matched-control post-TTT source
scalar_control=$FACTORIAL_RUN/arms/matched_control/step_$RL_STEP
training_split=758 official support pairs; dynamic online complete augmentation
query_split=272 official query outputs; evaluation only
arms=token005, token010, token010_gate098, token010_anneal
token_coefficients=0.05,0.10,0.10,0.10
minimum_candidate_cell_accuracy=0,0,0.98,0
token_exact_anneal_fractions=1.0/1.0,1.0/1.0,1.0/1.0,0.5/0.8
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
logical_rollouts_per_update=64
sft_coefficient=0.25
gradient_boundaries=4
credit_diagnostics=local/global advantage cosine and sign agreement/conflict
primary_metric=full ARC-AGI-2 pass@2, then ARC-1.5 hard100 pass@2
inference=random AIRV-32
EOF

validate_checkpoint() {
  local arm="$1" coef="$2" gate="$3" anneal_start="$4" anneal_end="$5"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  local metadata="$RUN_ROOT/arms/$arm/rl_run.json"
  test -s "$checkpoint" && test -s "$metadata" || return 1
  "$PY" - "$metadata" "$checkpoint" "$SOURCE" "$coef" "$gate" \
    "$anneal_start" "$anneal_end" <<'PY_VALIDATE'
import json,sys,torch
meta=json.load(open(sys.argv[1])); checkpoint,source=sys.argv[2:4]
coef,gate=map(float,sys.argv[4:6])
anneal_start,anneal_end=map(float,sys.argv[6:8])
assert meta['load_checkpoint']==source
assert meta['optimizer']=='adamw' and int(meta['steps'])==125
assert float(meta['learning_rate'])==1e-6
assert float(meta['token_exact_coef'])==coef
assert float(meta['token_exact_min_cell_accuracy'])==gate
assert float(meta['token_exact_anneal_start_fraction'])==anneal_start
assert float(meta['token_exact_anneal_end_fraction'])==anneal_end
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==125 and int(payload['total_steps'])==125
PY_VALIDATE
}

train_arm() {
  local arm="$1" coef="$2" gate="$3" anneal_start="$4" anneal_end="$5"
  local out="$RUN_ROOT/arms/$1"
  if validate_checkpoint "$arm" "$coef" "$gate" "$anneal_start" "$anneal_end" 2>/dev/null; then return; fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete token-exact arm: $out" >&2; exit 1;
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1 --generalization-advantage-coef 1 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --token-exact-coef "$coef" \
      --token-exact-min-cell-accuracy "$gate" \
      --token-exact-anneal-start-fraction "$anneal_start" \
      --token-exact-anneal-end-fraction "$anneal_end" \
      --checkpoint-interval "$RL_STEP" --checkpoint-keep 1 \
      --max-grad-norm 1 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
  validate_checkpoint "$arm" "$coef" "$gate" "$anneal_start" "$anneal_end"
}

metrics_valid() {
  local path="$1" checkpoint="$2"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==125; m=x['metrics']
for group in ('arc15_hard100','arc2_full120'):
  for k in (1,2,5,10,32): assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_METRICS
}

evaluate_arm() {
  local arm="$1" checkpoint="$2" out="$RUN_ROOT/evals/$1/airv32"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  metrics_valid "$metrics" "$checkpoint"
}

train_arm token005 0.05 0 1 1
train_arm token010 0.10 0 1 1
train_arm token010_gate098 0.10 0.98 1 1
train_arm token010_anneal 0.10 0 0.5 0.8
for arm in token005 token010 token010_gate098 token010_anneal; do
  evaluate_arm "$arm" "$RUN_ROOT/arms/$arm/step_$RL_STEP"
done

"$PY" - "$RUN_ROOT" "$FACTORIAL_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,factorial=map(Path,sys.argv[1:]); rows=[]
sources={
  'scalar':factorial/'evals/matched_control/airv32/step_125/metrics.json',
  **{arm:root/f'evals/{arm}/airv32/step_125/metrics.json'
     for arm in ('token005','token010','token010_gate098','token010_anneal')},
}
for arm,path in sources.items():
  x=json.loads(path.read_text()); m=x['metrics']
  rows.append({'arm':arm,'checkpoint':x['checkpoint'],
    **{f'{group}_pass@{k}':m[f'ARC/{group}/pass@{k}']
       for group in ('arc15_hard100','arc2_full120') for k in (1,2,5,10,32)},
    'cell_accuracy':m['all']['accuracy']})
rank=lambda r:(r['arc2_full120_pass@2'],r['arc15_hard100_pass@2'],
               r['arc2_full120_pass@1'],r['arc15_hard100_pass@1'],
               r['arc2_full120_pass@32'],r['arc15_hard100_pass@32'],
               r['cell_accuracy'])
summary={'protocol':'matched full-suite scalar versus PXPO-inspired small token-exact credit',
         'selection':'ARC2 p2, ARC1.5 p2, p1, pmax, then cell',
         'rows':rows,'winner':max(rows,key=rank),
         'query_labels_used_for_training':False}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/TOKEN_EXACT_SMALL_CONFLICT_COMPLETE"
echo "[$(date -Is)] token-exact small/conflict screen complete"
