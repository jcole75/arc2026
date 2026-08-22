#!/usr/bin/env bash
set -euo pipefail

# Fresh content-only control under the evaluator-decoded geometry contract.
# The reused historical content-only arm predates that geometry correction, so
# it cannot isolate the effect of the exact bonus from the dimension bonus.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_strict_exact_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
DECODED_RUN="$BASE/runs/drm_w2048_decoded_exact_grpo_replication_20260811"
WAIT_MARKER="${DRM_WAIT_MARKER:-$DECODED_RUN/DECODED_EXACT_GPU_EVALUATIONS_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_decoded_geometry_content_control_20260811}"
CONJOINT_RUN="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
SOURCE_DIR="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux"
SOURCE_CONFIG="$SOURCE_DIR/all_config.yaml"
SOURCE="$SOURCE_DIR/step_6250"
BASELINE="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL_DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
STEPS=125
MILESTONES=(25 125)
TRAIN_SEED=820102
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another geometry-matched control launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for decoded-exact GPU evaluations: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] decoded evaluations released; waiting for CUDA context exit"
  sleep 10
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" "$BASELINE/metrics.json" \
  "$BASELINE/evaluators/ARC/candidate_diagnostics.json" \
  "$DECODED_RUN/arms/decoded_exact/step_25" \
  "$DECODED_RUN/arms/decoded_exact/step_125" \
  "$DECODED_RUN/arms/decoded_exact/rl_run.json" \
  "$DECODED_RUN/arms/legacy_content_only/training_metrics.jsonl" \
  "$DECODED_RUN/arms/decoded_exact/training_metrics.jsonl" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing geometry-control input: $path" >&2; exit 1; }
done
"$PY" - "$BASELINE/metrics.json" "$SOURCE" <<'PY_BASELINE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['checkpoint']==sys.argv[2], (x['checkpoint'],sys.argv[2])
assert int(x['step'])==6250
for key in ('ARC/pass@1','ARC/pass@2','ARC/pass@5','ARC/pass@10','ARC/pass@32'):
    assert key in x['metrics']
PY_BASELINE

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_decoded_geometry_content_control_launcher.py \
    -k 'arc_reward or arc_decoded or decoded_exact or geometry_content_control'
  "$PY" -m pytest -q tests/test_audit_rl_training_activity.py \
    tests/test_audit_ttt_eval_lineage.py
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py scripts/audit_ttt_eval_lineage.py
  bash -n scripts/run_gh200_w2048_decoded_geometry_content_control.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$SOURCE_DIR/finetune_report.json" \
    --eval-data-root "$EVAL_DATA" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  "$PY" - "$RUN_ROOT/geometry_semantics_probe.json" <<'PY_GEOMETRY'
import json,sys,torch
from models.drm_rl import arc_verifier_reward

labels=torch.full((1,900),-100,dtype=torch.long)
labels[0,0:2]=torch.tensor([2,3])
# A non-color special-token label outside the submitted rectangle must not
# affect evaluator exactness, while it does affect historical content exact.
labels[0,899]=1
predictions=torch.zeros((1,900),dtype=torch.long)
predictions[0,0:2]=torch.tensor([2,3])
predictions[0,899]=4
_,content_metrics=arc_verifier_reward(predictions,labels,exact_mode='content_only')
_,decoded_metrics=arc_verifier_reward(predictions,labels,exact_mode='decoded')
assert float(content_metrics['exact'][0])==0.0
assert float(decoded_metrics['exact'][0])==1.0
assert torch.equal(content_metrics['dimensions'],decoded_metrics['dimensions'])
assert torch.equal(content_metrics['cell_accuracy'],decoded_metrics['cell_accuracy'])
assert torch.equal(content_metrics['invalid_fraction'],decoded_metrics['invalid_fraction'])
assert float(content_metrics['dimensions'][0])==1.0
assert float(content_metrics['cell_accuracy'][0])==1.0
assert float(content_metrics['invalid_fraction'][0])==0.5
json.dump({
 'status':'pass',
 'contract':'only exact selection differs between content_only and decoded',
 'dimensions':float(content_metrics['dimensions'][0]),
 'cell_accuracy':float(content_metrics['cell_accuracy'][0]),
 'invalid_fraction':float(content_metrics['invalid_fraction'][0]),
 'content_exact':float(content_metrics['exact'][0]),
 'decoded_exact':float(decoded_metrics['exact'][0]),
},open(sys.argv[1],'w'),indent=2,sort_keys=True)
PY_GEOMETRY
  "$PY" - \
    "$DECODED_RUN/arms/legacy_content_only/training_metrics.jsonl" \
    "$DECODED_RUN/arms/decoded_exact/training_metrics.jsonl" \
    "$RUN_ROOT/matched_step1_geometry_confound_audit.json" <<'PY_CONFOUND'
import json,math,sys

legacy=json.loads(open(sys.argv[1]).readline())
decoded=json.loads(open(sys.argv[2]).readline())
assert legacy['step']==decoded['step']==1
# The matched seed produced the same first-update candidates. These three
# equality checks make the dimension discrepancy implementation evidence, not
# an inference from two later diverged policies.
for key in ('rl/content_exact_without_shape','rl/cell_accuracy','rl/invalid_fraction'):
 assert math.isclose(float(legacy[key]),float(decoded[key]),rel_tol=0,abs_tol=1e-8)
legacy_dim=float(legacy['rl/dimensions'])
decoded_dim=float(decoded['rl/dimensions'])
assert decoded_dim-legacy_dim>0.5
exact_gap=(
 float(decoded['rl/decoded_exact'])
 - float(legacy['rl/content_exact_without_shape'])
)
reward_gap=float(decoded['rl/reward'])-float(legacy['rl/reward'])
explained_gap=2.0*exact_gap+0.5*(decoded_dim-legacy_dim)
assert math.isclose(reward_gap,explained_gap,rel_tol=0,abs_tol=2e-7)
json.dump({
 'status':'confounded',
 'reason':'matched step-1 candidates have different dimension reward semantics',
 'legacy_dimensions':legacy_dim,
 'decoded_dimensions':decoded_dim,
 'exact_rate_gap':exact_gap,
 'observed_reward_gap':reward_gap,
 'reward_gap_explained_by_exact_and_dimension_terms':explained_gap,
 'matched_content_exact':float(legacy['rl/content_exact_without_shape']),
 'matched_cell_accuracy':float(legacy['rl/cell_accuracy']),
 'matched_invalid_fraction':float(legacy['rl/invalid_fraction']),
},open(sys.argv[3],'w'),indent=2,sort_keys=True)
PY_CONFOUND
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL_DATA/eval_suite_manifest.json" <<'PY_DATA'
import json,sys
train,evaluation=(json.load(open(p)) for p in sys.argv[1:])
assert train['num_aug']==0 and evaluation['num_aug']==32
expected={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['task_groups']==evaluation['task_groups']==expected
PY_DATA
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
MODEL_CODE_SHA="$(sha256sum models/drm_rl.py | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
purpose=fresh content-only exact control under evaluator-decoded dense geometry
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
model_reward_code_sha256=$MODEL_CODE_SHA
source_pretraining_step=1650000
source_ttt_step=6250
source_ttt_examples=100000
training_rows=758 official support pairs with dynamic online complete augmentation
query_labels_used_for_training=false
arm=fresh_content_only
matched_treatment=$DECODED_RUN/arms/decoded_exact
only_causal_change=content-only versus evaluator-decoded exact selection
optimizer=adamw learning_rate=1e-6 updates=$STEPS
prompt_batch=8 group_size=4 augmentation_views=2 policy_epochs=1
sft_coefficient=0.25 position_coefficient=1 entropy_coefficient=0.001
gradient_boundaries=4
seed=$TRAIN_SEED
milestones=25,125
evaluation=full ARC-1.5 hard100 plus ARC-2 full120 AIRV32
selection=none; both milestones reported
EOF

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  test ! -e "$smoke/rl_run.json" || {
    echo "refusing to overwrite incomplete geometry-control smoke" >&2; exit 1;
  }
  mkdir -p "$smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name decoded_geometry_content_control_cuda_smoke \
      --steps 1 --policy-epochs 1 --prompt-batch-size 2 \
      --group-size 2 --augmentation-views 2 --augmentation-view-mode full \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1 --local-advantage-coef 1 \
      --exact-reward-mode content_only --token-objective reinforce \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 2 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$TRAIN_SEED" --wandb-mode disabled --disable-compile
  "$PY" - "$smoke/rl_run.json" "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
metadata=json.load(open(sys.argv[1]))
rows=[json.loads(line) for line in open(sys.argv[2]) if line.strip()]
assert metadata['exact_reward_mode']=='content_only'
assert len(rows)==1 and rows[0]['step']==1
assert math.isfinite(float(rows[0]['train/grad_norm']))
assert float(rows[0]['train/steps_per_second'])>0
assert 0<=float(rows[0]['rl/dimensions'])<=1
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

validate_checkpoint() {
  local step="$1" out="$RUN_ROOT/arm" checkpoint="$RUN_ROOT/arm/step_$1"
  test -s "$checkpoint" && test -s "$out/rl_run.json" || return 1
  "$PY" - "$out/rl_run.json" "$SOURCE" "$SOURCE_SHA" <<'PY_CHECKPOINT'
import hashlib,json,sys
m=json.load(open(sys.argv[1])); source,source_sha=sys.argv[2:]
assert m['load_checkpoint']==source and m['exact_reward_mode']=='content_only'
assert m['token_objective']=='reinforce' and m['optimizer']=='adamw'
assert float(m['learning_rate'])==1e-6 and int(m['steps'])==125
assert int(m['prompt_batch_size'])==8 and int(m['group_size'])==4
assert int(m['augmentation_views'])==2 and int(m['policy_epochs'])==1
assert int(m['gradient_boundaries'])==4 and float(m['sft_coef'])==0.25
assert float(m['position_coef'])==1 and float(m['entropy_coef'])==0.001
h=hashlib.sha256()
with open(source,'rb') as f:
 for block in iter(lambda:f.read(16<<20),b''): h.update(block)
assert h.hexdigest()==source_sha
PY_CHECKPOINT
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective reinforce --expected-checkpoint-step "$step" \
    --expected-total-steps "$STEPS" \
    --output "$out/activity_audit_step_$step.json" >/dev/null
}

if ! validate_checkpoint "$STEPS" 2>/dev/null; then
  test ! -e "$RUN_ROOT/arm/rl_run.json" || {
    echo "refusing to overwrite incomplete fresh content control" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name "$(basename "$RUN_ROOT")_fresh_content_only" \
      --steps "$STEPS" --policy-epochs 1 --prompt-batch-size 8 \
      --group-size 4 --augmentation-views 2 --augmentation-view-mode full \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1 --local-advantage-coef 1 \
      --exact-reward-mode content_only --token-objective reinforce \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval 25 --checkpoint-keep 6 --max-grad-norm 1 \
      --seed "$TRAIN_SEED" --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online --disable-compile
fi
for step in "${MILESTONES[@]}"; do validate_checkpoint "$step"; done

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" <<'PY_METRICS'
import collections,json,math,sys
from pathlib import Path
path=Path(sys.argv[1]); x=json.load(open(path)); metrics=x['metrics']
assert x['checkpoint']==sys.argv[2] and int(x['step'])==int(sys.argv[3])
for group in ('ARC','ARC/arc15_hard100','ARC/arc2_full120'):
 for k in (1,2,5,10,32): assert math.isfinite(float(metrics[f'{group}/pass@{k}']))
queries=json.load(open(path.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
assert len(queries)==272
assert collections.Counter(q['task_group'] for q in queries)=={
 'arc15_hard100':100,'arc2_full120':172,
}
PY_METRICS
}

evaluate_one() {
  local step="$1" checkpoint="$RUN_ROOT/arm/step_$1"
  local out="$RUN_ROOT/evals/fresh_content_only/airv32"
  local metrics="$out/step_$step/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$step" 2>/dev/null; then
    test ! -e "$metrics" || { echo "invalid existing metrics: $metrics" >&2; exit 1; }
    mkdir -p "$out"
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$out" --step "$step" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  metrics_valid "$metrics" "$checkpoint" "$step"
}
for step in "${MILESTONES[@]}"; do evaluate_one "$step"; done
touch "$RUN_ROOT/GEOMETRY_MATCHED_CONTROL_GPU_EVALUATIONS_COMPLETE"

for step in "${MILESTONES[@]}"; do
  fresh="$RUN_ROOT/evals/fresh_content_only/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$BASELINE/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$fresh" \
    --output "$RUN_ROOT/analysis/no_rl_vs_fresh_content_step${step}.json" \
    --paired-samples 100000 --seed "$EVAL_SEED"
  decoded="$DECODED_RUN/evals/decoded_exact/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$fresh" --treatment "$decoded" \
    --output "$RUN_ROOT/analysis/fresh_content_vs_decoded_exact_step${step}.json" \
    --paired-samples 100000 --seed "$EVAL_SEED"
done

"$PY" - "$RUN_ROOT" "$DECODED_RUN" "$BASELINE/metrics.json" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,decoded,baseline=map(Path,sys.argv[1:])
def row(name,path,step):
 x=json.load(open(path)); m=x['metrics']
 return {'arm':name,'step':step,
  **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc15_pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc2_pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
  'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')}
rows=[row('no_rl',baseline,6250)]
for step in (25,125):
 rows.append(row('fresh_content_only',root/f'evals/fresh_content_only/airv32/step_{step}/metrics.json',step))
 rows.append(row(f'decoded_exact_step{step}',decoded/f'evals/decoded_exact/airv32/step_{step}/metrics.json',step))
payload={
 'status':'complete',
 'causal_contrast':'fresh content-only versus decoded exact under identical evaluator-decoded dense geometry',
 'suite':'ARC-1.5 hard100 plus ARC-2 full120','airv':32,'rows':rows,
}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_SUMMARY

touch "$RUN_ROOT/GEOMETRY_MATCHED_CONTENT_CONTROL_COMPLETE"
echo "[$(date -Is)] geometry-matched content control complete"
