#!/usr/bin/env bash
set -euo pipefail

# Comparison of the historical content-only ARC RL reward contract versus the
# evaluator-aligned contract. This is not a one-factor causal comparison: the
# corrected code also changes dimension semantics to use the submitted ARC
# rectangle. The filename is
# retained for queue compatibility; the zero-outside "strict" treatment was
# aborted after proving that it did not match the deployed evaluator.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_strict_exact_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_rl_clean_tail_full_confirmation_20260811/GPU_EVALUATIONS_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_decoded_exact_grpo_replication_20260811}"
LEGACY_RUN="$BASE/runs/drm_w2048_strict_exact_grpo_replication_20260811"
SOURCE_DIR="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux"
SOURCE_CONFIG="$SOURCE_DIR/all_config.yaml"
SOURCE="$SOURCE_DIR/step_6250"
BASELINE="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL_DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
STEPS=125
MILESTONES=(25 125)
ARMS=(legacy_content_only decoded_exact)
TRAIN_SEED=820102
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another decoded-exact replication launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for full RL/clean-tail confirmation: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
  sleep 10
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" "$BASELINE/metrics.json" \
  "$BASELINE/evaluators/ARC/candidate_diagnostics.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing decoded-exact replication input: $path" >&2; exit 1; }
done
"$PY" - "$BASELINE/metrics.json" "$SOURCE" <<'PY_BASELINE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['checkpoint']==sys.argv[2], (x['checkpoint'],sys.argv[2])
assert int(x['step'])==6250
for key in ('ARC/pass@1','ARC/pass@2','ARC/pass@5','ARC/pass@10','ARC/pass@32'):
    assert key in x['metrics']
PY_BASELINE
for path in "$LEGACY_RUN/arms/legacy_content_only/step_25" \
  "$LEGACY_RUN/arms/legacy_content_only/step_125" \
  "$LEGACY_RUN/arms/legacy_content_only/rl_run.json" \
  "$LEGACY_RUN/arms/legacy_content_only/training_metrics.jsonl"; do
  test -s "$path" || { echo "missing matched legacy control: $path" >&2; exit 1; }
done
if ! test -e "$RUN_ROOT/arms/legacy_content_only"; then
  ln -s "$LEGACY_RUN/arms/legacy_content_only" "$RUN_ROOT/arms/legacy_content_only"
fi

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_strict_exact_grpo_launcher.py \
    -k 'arc_reward or arc_decoded or decoded_exact or metadata_defaults_to_evaluator'
  "$PY" -m pytest -q tests/test_audit_rl_training_activity.py
  "$PY" -m pytest -q tests/test_train_drm_rl_views.py
  "$PY" -m pytest -q tests/test_audit_ttt_eval_lineage.py
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py scripts/audit_rl_exact_reward_provenance.py \
    scripts/audit_ttt_eval_lineage.py
  bash -n scripts/run_gh200_w2048_strict_exact_grpo_replication.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$SOURCE_DIR/finetune_report.json" \
    --eval-data-root "$EVAL_DATA" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL_DATA/eval_suite_manifest.json" <<'PY_PREFLIGHT'
import json,sys
import inspect
from puzzle_dataset import augment_arc_batch
train,evaluation=map(lambda p:json.load(open(p)),sys.argv[1:])
assert 'dihedral_ids' in inspect.signature(augment_arc_batch).parameters
assert train['num_aug']==0
assert evaluation['num_aug']==32
expected={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['task_groups']==evaluation['task_groups']==expected
PY_PREFLIGHT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
purpose=historical versus evaluator-aligned full reward contract comparison
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1650000
source_ttt_step=6250
source_ttt_examples=100000
source_ttt_endpoint=clean input; input corruption and auxiliary coefficient zero
training_rows=758 official support pairs with dynamic online complete augmentation
query_labels_used_for_training=false
arms=legacy_content_only,decoded_exact
known_confound=exact reward and dimension geometry semantics both differ
optimizer=adamw learning_rate=1e-6 updates=125
prompt_batch=8 group_size=4 augmentation_views=2 policy_epochs=1
sft_coefficient=0.25 position_coefficient=1 entropy_coefficient=0.001
gradient_boundaries=4
milestones=25,125
evaluation=full ARC-1.5 hard100 plus ARC-2 full120 AIRV32
selection=none; every arm and milestone reported
EOF

# Exercise the exact dynamic-view path on CUDA before creating either formal
# arm.  This catches source-contract drift (especially puzzle augmentation)
# and estimates the actual width-2048 memory/throughput at a smaller safe batch.
if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  if ! test -s "$smoke/step_1"; then
    test ! -e "$smoke/rl_run.json" || {
      echo "refusing to overwrite incomplete decoded-exact CUDA smoke" >&2; exit 1;
    }
    mkdir -p "$smoke"
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --run-name decoded_exact_replication_cuda_smoke \
        --steps 1 --policy-epochs 1 --prompt-batch-size 2 \
        --group-size 2 --augmentation-views 2 --augmentation-view-mode full \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --generalization-advantage-coef 1 --local-advantage-coef 1 \
        --exact-reward-mode decoded --token-objective reinforce \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 2 \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$TRAIN_SEED" --wandb-mode disabled --disable-compile
  fi
  "$PY" - "$smoke/rl_run.json" "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
metadata=json.load(open(sys.argv[1]))
rows=[json.loads(line) for line in open(sys.argv[2])]
assert metadata['exact_reward_mode']=='decoded'
assert metadata['exact_reward_semantics']==(
 'evaluator_maximum_color_rectangle_at_augmented_output_origin')
assert metadata['augmentation_views']==2 and metadata['group_size']==2
assert len(rows)==1 and rows[0]['step']==1
assert math.isfinite(float(rows[0]['train/grad_norm']))
assert float(rows[0]['train/steps_per_second'])>0
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

mode_for_arm() {
  test "$1" = decoded_exact && echo decoded || echo content_only
}

validate_checkpoint() {
  local arm="$1" step="$2" mode
  mode="$(mode_for_arm "$arm")"
  local out="$RUN_ROOT/arms/$arm" checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" && test -s "$out/rl_run.json" || return 1
  "$PY" - "$out/rl_run.json" "$SOURCE" "$SOURCE_SHA" "$mode" <<'PY_VALIDATE'
import hashlib,json,sys
m=json.load(open(sys.argv[1])); source,source_sha,mode=sys.argv[2:]
assert m['load_checkpoint']==source
assert m['token_objective']=='reinforce' and m['exact_reward_mode']==mode
semantics=(
 'evaluator_maximum_color_rectangle_at_augmented_output_origin'
 if mode=='decoded' else 'historical_target_content_match_ignoring_padded_canvas'
)
assert m['exact_reward_semantics']==semantics
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert int(m['steps'])==125 and int(m['prompt_batch_size'])==8
assert int(m['group_size'])==4 and int(m['augmentation_views'])==2
assert int(m['policy_epochs'])==1 and int(m['gradient_boundaries'])==4
assert float(m['sft_coef'])==0.25 and float(m['position_coef'])==1
assert float(m['entropy_coef'])==0.001
h=hashlib.sha256()
with open(source,'rb') as f:
 for block in iter(lambda:f.read(16<<20),b''): h.update(block)
assert h.hexdigest()==source_sha
PY_VALIDATE
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective reinforce --expected-checkpoint-step "$step" \
    --expected-total-steps "$STEPS" --output "$out/activity_audit_step_$step.json" >/dev/null
}

train_arm() {
  local arm="$1" mode out
  mode="$(mode_for_arm "$arm")"; out="$RUN_ROOT/arms/$arm"
  if ! validate_checkpoint "$arm" "$STEPS" 2>/dev/null; then
    test ! -e "$out/rl_run.json" || {
      echo "refusing to overwrite incomplete decoded-exact arm: $arm" >&2; exit 1;
    }
    mkdir -p "$out"
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$out" \
        --run-name "$(basename "$RUN_ROOT")_$arm" \
        --steps "$STEPS" --policy-epochs 1 --prompt-batch-size 8 \
        --group-size 4 --augmentation-views 2 --augmentation-view-mode full \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --generalization-advantage-coef 1 --local-advantage-coef 1 \
        --exact-reward-mode "$mode" --token-objective reinforce \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
        --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --checkpoint-interval 25 --checkpoint-keep 6 --max-grad-norm 1 \
        --seed "$TRAIN_SEED" --wandb-project ARC-2026-DRM-RL \
        --wandb-mode online --disable-compile
  fi
  for step in "${MILESTONES[@]}"; do validate_checkpoint "$arm" "$step"; done
}
for arm in "${ARMS[@]}"; do train_arm "$arm"; done

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" <<'PY_METRICS'
import collections,json,math,sys
from pathlib import Path
path=Path(sys.argv[1]); x=json.load(open(path)); m=x['metrics']
assert x['checkpoint']==sys.argv[2] and int(x['step'])==int(sys.argv[3])
for group in ('ARC','ARC/arc15_hard100','ARC/arc2_full120'):
 for k in (1,2,5,10,32): assert math.isfinite(float(m[f'{group}/pass@{k}']))
q=json.load(open(path.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
assert len(q)==272
assert collections.Counter(x['task_group'] for x in q)=={
 'arc15_hard100':100,'arc2_full120':172,
}
PY_METRICS
}

evaluate_one() {
  local arm="$1" step="$2"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  local out="$RUN_ROOT/evals/$arm/airv32"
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
for arm in "${ARMS[@]}"; do
  for step in "${MILESTONES[@]}"; do evaluate_one "$arm" "$step"; done
done

# Release the next GPU-only consumer while the four paired CPU bootstraps run.
# All four metrics artifacts have passed checkpoint and full-suite validation.
touch "$RUN_ROOT/DECODED_EXACT_GPU_EVALUATIONS_COMPLETE"

# CPU-only paired analysis follows every GPU evaluation.
for arm in "${ARMS[@]}"; do
  for step in "${MILESTONES[@]}"; do
    treatment="$RUN_ROOT/evals/$arm/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$BASELINE/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$treatment" \
      --output "$RUN_ROOT/analysis/no_rl_vs_${arm}_step${step}.json" \
      --paired-samples 100000 --seed "$EVAL_SEED"
  done
done

"$PY" - "$RUN_ROOT" "$BASELINE/metrics.json" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); baseline=Path(sys.argv[2])
def row(name,path,step):
 x=json.load(open(path)); m=x['metrics']
 diagnostics=json.load(open(path.parent/'evaluators/ARC/candidate_diagnostics.json'))
 queries=diagnostics['queries']; assert len(queries)==272
 ranks=[int(q['correct_rank']) for q in queries if q.get('correct_rank') is not None]
 votes=[]
 for q in queries:
  if q.get('correct_rank') is None: continue
  votes.append(int(next(c for c in q['ranked_candidates'] if c.get('is_correct'))['vote_count']))
 return {'arm':name,'step':step,
  **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc15_pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc2_pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'query_exact_count@{k}':sum(r<=k for r in ranks) for k in (1,2,5,10,32)},
  'oracle_query_count':len(ranks),
  'mean_correct_rank':sum(ranks)/len(ranks) if ranks else None,
  'mean_correct_vote_count':sum(votes)/len(votes) if votes else None,
  'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')}
rows=[row('no_rl',baseline,6250)]
for arm in ('legacy_content_only','decoded_exact'):
 for step in (25,125):
  rows.append(row(arm,root/f'evals/{arm}/airv32/step_{step}/metrics.json',step))
training={}
for arm in ('legacy_content_only','decoded_exact'):
 records=[json.loads(line) for line in
  (root/f'arms/{arm}/training_metrics.jsonl').read_text().splitlines() if line.strip()]
 assert [r['step'] for r in records]==list(range(1,126))
 keys=('rl/reward','rl/content_exact_without_shape','rl/strict_exact',
       'rl/dimensions','rl/invalid_fraction','rl/active_group_fraction',
       'rl/exact_all_wrong_group_fraction','rl/exact_mixed_group_fraction',
       'rl/reward_std','train/grad_norm')
 if all('rl/decoded_exact' in r for r in records):
  keys=keys+('rl/decoded_exact',)
 means={key:sum(float(r[key]) for r in records)/len(records) for key in keys}
 means.update({
  'historical_content_exact_bonus':2*means['rl/content_exact_without_shape'],
  'strict_exact_bonus':2*means['rl/strict_exact'],
  'decoded_exact_bonus':2*means.get('rl/decoded_exact',0.0),
  'dimension_bonus':0.5*means['rl/dimensions'],
  'outside_invalid_penalty':-0.25*means['rl/invalid_fraction'],
  'legacy_spatial_reward_term':2*means['rl/content_exact_without_shape']
    +0.5*means['rl/dimensions']-0.25*means['rl/invalid_fraction'],
  'strict_spatial_reward_term':2*means['rl/strict_exact']
    +0.5*means['rl/dimensions']-0.25*means['rl/invalid_fraction'],
 })
 training[arm]=means
payload={'schema_version':1,'status':'complete',
 'protocol':'historical versus evaluator-aligned full reward-contract comparison',
 'causal_exact_only_comparison':False,
 'known_confound':'dimension geometry semantics differ in addition to exact reward',
 'suite':'ARC-1.5 hard100 plus ARC-2 full120','airv':32,
 'query_labels_used_for_training':False,'query_labels_used_for_selection':False,
 'training_telemetry_means':training,'rows':rows}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY

"$PY" scripts/audit_rl_exact_reward_provenance.py \
  --root "$BASE/runs" \
  --output "$RUN_ROOT/exact_reward_provenance_after_replication.json" >/dev/null
"$PY" - "$RUN_ROOT/exact_reward_provenance_after_replication.json" <<'PY_PROVENANCE'
import json,sys
x=json.load(open(sys.argv[1])); counts=x['classification_counts']
assert counts.get('decoded',0)>=1 and counts.get('content_only',0)>=1
PY_PROVENANCE

touch "$RUN_ROOT/DECODED_EXACT_GRPO_REPLICATION_COMPLETE"
echo "[$(date -Is)] evaluator-decoded exact GRPO replication complete"
