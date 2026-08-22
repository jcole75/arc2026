#!/usr/bin/env bash
set -euo pipefail

# PAPO-inspired DRM factorial.  It separates Step-Aware Process Rewards (SPR)
# from Entropy-Guided Historical Re-enactment (EHR), then combines them.  EHR
# is deliberately labeled as a batch-shared bounded-memory approximation:
# PAPO samples a distinct historical timestep for every rollout trajectory.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_papo_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_source_high_oracle_papo_factorial_rl_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_conjoint_noaux_strict_verifier_dopsd_20260811/FULL_GPU_EVALUATIONS_COMPLETE}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
TTT_REPORT="$CONJOINT_RUN/ttt/source/finetune_report.json"
NO_RL_METRICS="$CONJOINT_RUN/evals/post_ttt/source/airv32/step_6250/metrics.json"
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another PAPO launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
  sleep 10
done

while ! test -f "$BATCH_RUN/INFERENCE_BATCH_SCREEN_COMPLETE"; do
  echo "[$(date -Is)] waiting for inference batch screen"
  sleep 60
done

if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json,sys
batch=int(json.load(open(sys.argv[1]))['recommended_inference_batch'])
assert batch in {192,256,384,512,768}
print(batch)
PY_BATCH
)"
fi

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" "$TTT_REPORT" "$NO_RL_METRICS" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing PAPO input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_papo_launcher.py tests/test_audit_ttt_eval_lineage.py \
    tests/test_audit_rl_training_activity.py \
    -k 'papo or sampled_boundary_completion or lineage or activity'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_ttt_eval_lineage.py scripts/audit_rl_training_activity.py
  bash -n scripts/run_gh200_w2048_papo_factorial_rl.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$TTT_REPORT" --eval-data-root "$EVAL_DATA" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL_DATA/eval_suite_manifest.json" <<'PY_DATA_PREFLIGHT'
import json,sys
train,evaluation=(json.load(open(path)) for path in sys.argv[1:])
expected={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['num_aug']==0 and train['task_groups']==expected
assert evaluation['num_aug']==32 and evaluation['task_groups']==expected
PY_DATA_PREFLIGHT

  if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
    smoke="$RUN_ROOT/cuda_smoke"
    test ! -e "$smoke/rl_run.json" || {
      echo "refusing to overwrite incomplete PAPO CUDA smoke" >&2; exit 1;
    }
    mkdir -p "$smoke"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --run-name drm_w2048_papo_cuda_smoke \
        --steps 1 --prompt-batch-size 2 --group-size 2 \
        --augmentation-views 1 --augmentation-view-mode full \
        --local-advantage-coef 1 --generalization-advantage-coef 1 \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --exact-reward-mode decoded \
        --token-temperature 0.9 --position-temperature 0.5 \
        --gradient-boundaries 2 \
        --gradient-boundary-selection papo_entropy_weighted \
        --papo-entropy-alpha 1 --stepwise-advantage-coef 1 \
        --stepwise-credit-mode papo_one_shot \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --disable-compile --wandb-mode disabled
    "$PY" - "$smoke/training_metrics.jsonl" \
      "$RUN_ROOT/cuda_throughput_preflight.json" <<'PY_CUDA_PREFLIGHT'
import json,math,sys
rows=[json.loads(line) for line in open(sys.argv[1]) if line.strip()]
assert len(rows)==1
row=rows[0]
rate=float(row['train/steps_per_second'])
allocated=float(row['train/max_cuda_memory_allocated_gib'])
reserved=float(row['train/max_cuda_memory_reserved_gib'])
assert math.isfinite(rate) and rate>0
assert 0<allocated<=reserved<95
payload={'status':'pass','training_shape':{'prompt_batch':2,'group_size':2,
 'augmentation_views':1,'gradient_boundaries':2},'steps_per_second':rate,
 'max_cuda_memory_allocated_gib':allocated,
 'max_cuda_memory_reserved_gib':reserved}
open(sys.argv[2],'w').write(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_CUDA_PREFLIGHT
    touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
  fi
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2606.08501
design=2x2 terminal control versus SPR only versus EHR only versus SPR plus EHR
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
source_selection=post-TTT source arm with greatest pre-RL AIRV-32 oracle coverage
source_selection_is_label_informed=true mechanistic experiment only
source_ttt_updates=6250
source_ttt_examples=100000 dynamic online complete augmentation
training_split=758 official support pairs only
evaluation_split=ARC-1.5 hard100 plus full ARC-AGI-2, 272 query outputs
optimizer=adamw
learning_rate=1e-6
exact_reward_mode=decoded evaluator maximum-color-rectangle semantics
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2 complete online views
gradient_boundaries=4
papo_spr=terminal verifier plus sampled behavior-policy one-step verifier
papo_ehr=Gumbel top-k batch-shared states weighted by masked-token entropy power alpha
papo_entropy_alpha=1.0
papo_fidelity=authentic cached states and sampled one-step reward; EHR is shared across batch rather than sampled independently per rollout
eval_batch=$EVAL_BATCH selected by label-free throughput screen
primary_metric=combined and ARC-2 pass@2; report all arms without winner-only filtering
EOF

validate_checkpoint() {
  local arm="$1" selection="$2" process_coef="$3"
  local out="$RUN_ROOT/arms/$arm"
  local checkpoint="$out/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$out/rl_run.json" \
    && test -s "$out/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$out/rl_run.json" "$SOURCE" "$SOURCE_SHA" \
    "$selection" "$process_coef" <<'PY_VALIDATE'
import hashlib,json,sys,torch
checkpoint,metadata,source,source_sha,selection,process_coef=sys.argv[1:]
m=json.load(open(metadata)); process_coef=float(process_coef)
assert m['load_checkpoint']==source and int(m['steps'])==125
assert m['exact_reward_mode']=='decoded'
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert int(m['prompt_batch_size'])==8 and int(m['group_size'])==4
assert int(m['augmentation_views'])==2 and int(m['gradient_boundaries'])==4
assert m['gradient_boundary_selection']==selection
assert float(m['papo_entropy_alpha'])==1.0
assert float(m['stepwise_advantage_coef'])==process_coef
expected='papo_one_shot' if process_coef else 'terminal_delta'
assert m['stepwise_credit_mode']==expected
h=hashlib.sha256()
with open(source,'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
assert h.hexdigest()==source_sha
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==125 and int(p['total_steps'])==125
PY_VALIDATE
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective reinforce --expected-checkpoint-step "$RL_STEP" \
    --expected-total-steps "$RL_STEP" \
    --output "$out/activity_audit.json" >/dev/null
}

train_arm() {
  local arm="$1" selection="$2" process_coef="$3"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$selection" "$process_coef" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete PAPO arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete PAPO arm: $out" >&2; exit 1;
  }
  mkdir -p "$out"
  local -a process_args=(--stepwise-credit-mode terminal_delta)
  if test "$process_coef" != 0; then
    process_args=(--stepwise-advantage-coef "$process_coef" \
      --stepwise-credit-mode papo_one_shot)
  fi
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
      --position-coef 1 --entropy-coef 0.001 --exact-reward-mode decoded \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --gradient-boundary-selection "$selection" \
      --papo-entropy-alpha 1 "${process_args[@]}" \
      --checkpoint-interval "$RL_STEP" --checkpoint-keep 1 \
      --max-grad-norm 1 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
  validate_checkpoint "$arm" "$selection" "$process_coef"
}

metrics_valid() {
  local path="$1" checkpoint="$2"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
path=Path(sys.argv[1]); payload=json.loads(path.read_text())
assert payload['checkpoint']==sys.argv[2] and int(payload['step'])==125
m=payload['metrics']
for group in ('ARC','ARC/arc15_hard100','ARC/arc2_full120'):
 for k in (1,2,5,10,32): assert math.isfinite(float(m[f'{group}/pass@{k}']))
queries=json.loads((path.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(queries)==272
assert Counter(row['task_group'] for row in queries)=={
 'arc15_hard100':100,'arc2_full120':172}
assert len({row['task_name'] for row in queries})==220
PY_METRICS
}

evaluate_arm() {
  local arm="$1"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then return; fi
  test ! -e "$metrics" || {
    echo "refusing invalid existing PAPO metrics: $metrics" >&2; exit 1;
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]" \
      +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint"
}

train_arm terminal_control random_uniform_all 0
train_arm spr_only random_uniform_all 1
train_arm ehr_only papo_entropy_weighted 0
train_arm papo_combined papo_entropy_weighted 1
for arm in terminal_control spr_only ehr_only papo_combined; do evaluate_arm "$arm"; done

"$PY" - "$RUN_ROOT" "$NO_RL_METRICS" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); no_rl=Path(sys.argv[2])
def row(name,path):
    x=json.loads(path.read_text()); m=x['metrics']
    return {'arm':name,'checkpoint':x['checkpoint'],
      'combined':{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
      'arc15_hard100':{f'pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
      'arc2_full120':{f'pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
      'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')}
rows=[row('no_rl',no_rl)]
for arm in ('terminal_control','spr_only','ehr_only','papo_combined'):
    rows.append(row(arm,root/f'evals/{arm}/airv32/step_125/metrics.json'))
summary={'protocol':'PAPO-inspired 2x2 SPR/EHR factorial from one fixed post-TTT source',
 'paper_fidelity':'SPR faithful sampled one-step reward; authentic cached states; batch-shared EHR approximation',
 'selection':'report all arms; no query-label winner promotion','rows':rows}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

if ! test -f "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"; then
  test -s "$RUN_ROOT/summary.json"
  for arm in terminal_control spr_only ehr_only papo_combined; do
    checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
    test -s "$checkpoint"
    metrics_valid "$RUN_ROOT/evals/$arm/airv32/step_$RL_STEP/metrics.json" \
      "$checkpoint"
  done
  find "$RUN_ROOT/arms" -type f -name 'training_state_step_*.pt' -delete
  rm -f "$RUN_ROOT/cuda_smoke/step_1" \
    "$RUN_ROOT/cuda_smoke/training_state_step_1.pt"
  touch "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
fi

touch "$RUN_ROOT/PAPO_FACTORIAL_COMPLETE"
echo "[$(date -Is)] PAPO-inspired factorial complete"
