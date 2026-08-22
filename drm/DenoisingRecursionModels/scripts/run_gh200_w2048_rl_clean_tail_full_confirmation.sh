#!/usr/bin/env bash
set -euo pipefail

# Diagnostic full-suite confirmation for the two most informative clean-policy
# distillation checkpoints and the two non-dominated conjoint clean-tail arms.
# Arm choice is frozen from the smaller dev50 study.  Every arm is reported;
# full-suite query labels never select a checkpoint or trigger a later run.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_topd_transfer_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_conjoint50k_spatial_frontier_screen_20260810/SPATIAL_FRONTIER_SCREEN_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_rl_clean_tail_full_confirmation_20260811}"
REFERENCE_RUN="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
TOPD_RUN="$BASE/runs/drm_w2048_conjoint_noaux_topd_source_teacher_20260810"
DOPSD_RUN="$BASE/runs/drm_w2048_conjoint_noaux_current_dopsd_20260810"
TAIL_RUN="$BASE/runs/drm_w2048_conjoint_clean_tail_screen_20260810"
EVAL_DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED=20260808

declare -A CHECKPOINTS=(
  [topd_transfer_1e6_step25]="$TOPD_RUN/arms/transfer_1e6/step_25"
  [dopsd_symmetric_jsd_step125]="$DOPSD_RUN/arms/symmetric_jsd/step_125"
  [clean_tail05]="$TAIL_RUN/ttt/tail05/step_6250"
  [clean_tail20]="$TAIL_RUN/ttt/tail20/step_6250"
)
declare -A STEPS=(
  [topd_transfer_1e6_step25]=25
  [dopsd_symmetric_jsd_step125]=125
  [clean_tail05]=6250
  [clean_tail20]=6250
)
declare -A CONTROLS=(
  [topd_transfer_1e6_step25]="$REFERENCE_RUN/evals/post_ttt/input_denoising_lite_no_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
  [dopsd_symmetric_jsd_step125]="$REFERENCE_RUN/evals/post_ttt/input_denoising_lite_no_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
  [clean_tail05]="$REFERENCE_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
  [clean_tail20]="$REFERENCE_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
)
ARMS=(topd_transfer_1e6_step25 dopsd_symmetric_jsd_step125 clean_tail05 clean_tail20)

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/analysis" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another full-confirmation launcher owns the lock"; exit 0; }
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

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  for marker in \
    "$TOPD_RUN/TOPD_TRANSFER_COMPLETE" \
    "$DOPSD_RUN/DOPSD_CURRENT_COMPLETE" \
    "$TAIL_RUN/CONJOINT_CLEAN_TAIL_SCREEN_COMPLETE"; do
    test -f "$marker" || { echo "missing predecessor marker: $marker" >&2; exit 1; }
  done
  for path in \
    "$EVAL_DATA/eval_suite_manifest.json" "$EVAL_DATA/test_puzzles.json" \
    "$TOPD_RUN/arms/transfer_1e6/activity_audit_step_25.json" \
    "$DOPSD_RUN/arms/symmetric_jsd/activity_audit_step_125.json" \
    "$TAIL_RUN/ttt/tail05/input_denoising_endpoint_audit.json" \
    "$TAIL_RUN/ttt/tail20/input_denoising_endpoint_audit.json"; do
    test -s "$path" || { echo "missing confirmation input: $path" >&2; exit 1; }
  done
  for arm in "${ARMS[@]}"; do
    test -s "${CHECKPOINTS[$arm]}" || {
      echo "missing checkpoint for $arm: ${CHECKPOINTS[$arm]}" >&2; exit 1;
    }
    test -s "${CONTROLS[$arm]}" || {
      echo "missing control diagnostics for $arm" >&2; exit 1;
    }
  done
  "$PY" - \
    "$EVAL_DATA/eval_suite_manifest.json" \
    "$TOPD_RUN/arms/transfer_1e6/activity_audit_step_25.json" \
    "$DOPSD_RUN/arms/symmetric_jsd/activity_audit_step_125.json" \
    "$TAIL_RUN/ttt/tail05/input_denoising_endpoint_audit.json" \
    "$TAIL_RUN/ttt/tail20/input_denoising_endpoint_audit.json" <<'PY_PREFLIGHT'
import json,sys
manifest=json.load(open(sys.argv[1]))
assert manifest['num_aug']==32
assert manifest['task_groups']=={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
for path in sys.argv[2:4]:
 audit=json.load(open(path)); assert audit['status']=='pass',path
 assert audit['changed_non_frozen_tensor_count']>0,path
 assert audit['frozen_tensors_unchanged'] is True,path
for path in sys.argv[4:]:
 audit=json.load(open(path)); assert audit['status']=='pass',path
 actual=audit['actual']
 assert actual['anneal_scale']==0.0,path
 assert actual['clean_probability']==1.0,path
 assert actual['masked_cell_fraction']==0.0,path
 assert actual['reconstruction_weight']==0.0,path
 assert actual['weighted_aux_loss']==0.0,path
PY_PREFLIGHT
  "$PY" -m py_compile evaluate_checkpoint.py \
    scripts/compare_arc_candidate_ranks.py scripts/analyze_arc_submission.py
  bash -n scripts/run_gh200_w2048_rl_clean_tail_full_confirmation.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
purpose=full ARC-1.5 hard100 plus ARC-2 full120 diagnostic confirmation
airv=32
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
remasking=random
arms=topd_transfer_1e6_step25,dopsd_symmetric_jsd_step125,clean_tail05,clean_tail20
arm_selection=frozen from dev50; all prespecified arms reported
full_suite_query_label_selection=false
later_airv128_trigger=false
EOF

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" <<'PY_METRICS'
import collections,json,sys
from pathlib import Path
x=json.load(open(sys.argv[1])); m=x['metrics']
assert x['checkpoint']==sys.argv[2] and int(x['step'])==int(sys.argv[3])
for key in ('ARC/pass@1','ARC/pass@2','ARC/pass@5','ARC/pass@10','ARC/pass@32',
            'ARC/arc15_hard100/pass@2','ARC/arc2_full120/pass@2'):
 assert key in m,key
diagnostics=json.load(open(Path(sys.argv[1]).parent/'evaluators/ARC/candidate_diagnostics.json'))
queries=diagnostics['queries']
assert len(queries)==272
assert collections.Counter(q['task_group'] for q in queries)=={
 'arc15_hard100':100,'arc2_full120':172,
}
PY_METRICS
}

evaluate_arm() {
  local arm="$1"
  local checkpoint="${CHECKPOINTS[$arm]}" step="${STEPS[$arm]}"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$step/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$step" 2>/dev/null; then
    test ! -e "$metrics" || {
      echo "refusing to overwrite invalid metrics: $metrics" >&2; exit 1;
    }
    mkdir -p "$out"
    echo "[$(date -Is)] evaluating $arm on full suite AIRV-32"
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  metrics_valid "$metrics" "$checkpoint" "$step"
  local arc="$out/step_$step/evaluators/ARC"
  if ! test -s "$arc/submission_shape_diagnostic.json"; then
    "$PY" scripts/analyze_arc_submission.py \
      --submission "$arc/submission.json" \
      --solutions "$EVAL_DATA/test_puzzles.json" \
      --output "$arc/submission_shape_diagnostic.json"
  fi
}

for arm in "${ARMS[@]}"; do evaluate_arm "$arm"; done

# License the next serialized GPU consumer before the CPU-only paired
# bootstraps below finish. Every metrics file has already passed checkpoint
# identity and exact 272-query coverage validation at this point.
touch "$RUN_ROOT/GPU_EVALUATIONS_COMPLETE"

# Keep the GH200 continuously occupied: defer CPU-only paired bootstraps until
# every GPU evaluation has completed.
for arm in "${ARMS[@]}"; do
  step="${STEPS[$arm]}"
  treatment="$RUN_ROOT/evals/$arm/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
  comparison="$RUN_ROOT/analysis/${arm}_minus_control.json"
  if ! test -s "$comparison"; then
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "${CONTROLS[$arm]}" --treatment "$treatment" \
      --output "$comparison" --paired-samples 100000 --seed "$EVAL_SEED"
  fi
done

"$PY" - "$RUN_ROOT" "$REFERENCE_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,reference=map(Path,sys.argv[1:])
specs={
 'no_rl_noaux_control':(reference/'evals/post_ttt/input_denoising_lite_no_aux/airv32/step_6250/metrics.json','noaux'),
 'annealed_tail10_control':(reference/'evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/metrics.json','tail10'),
 'topd_transfer_1e6_step25':(root/'evals/topd_transfer_1e6_step25/airv32/step_25/metrics.json','noaux'),
 'dopsd_symmetric_jsd_step125':(root/'evals/dopsd_symmetric_jsd_step125/airv32/step_125/metrics.json','noaux'),
 'clean_tail05':(root/'evals/clean_tail05/airv32/step_6250/metrics.json','tail10'),
 'clean_tail20':(root/'evals/clean_tail20/airv32/step_6250/metrics.json','tail10'),
}
rows=[]
for arm,(path,control) in specs.items():
 x=json.load(open(path)); m=x['metrics']
 diagnostics=json.load(open(path.parent/'evaluators/ARC/candidate_diagnostics.json'))
 queries=diagnostics['queries']; assert len(queries)==272
 ranks=[int(q['correct_rank']) for q in queries if q.get('correct_rank') is not None]
 votes=[]
 for q in queries:
  if q.get('correct_rank') is None: continue
  winner=next(c for c in q['ranked_candidates'] if c.get('is_correct'))
  votes.append(int(winner['vote_count']))
 query_counts={f'query_exact_count@{k}':sum(r<=k for r in ranks) for k in (1,2,5,10,32)}
 group_query_counts={group:{f'query_exact_count@{k}':sum(
  q.get('correct_rank') is not None and int(q['correct_rank'])<=k
  for q in queries if q['task_group']==group) for k in (1,2,5,10,32)}
  for group in ('arc15_hard100','arc2_full120')}
 rows.append({'arm':arm,'control_family':control,'checkpoint':x['checkpoint'],'step':x['step'],
  **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc15_pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc2_pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
  **query_counts,'group_query_exact_counts':group_query_counts,
  'oracle_query_count':len(ranks),
  'mean_correct_rank':sum(ranks)/len(ranks) if ranks else None,
  'mean_correct_vote_count':sum(votes)/len(votes) if votes else None,
  'cell_accuracy':m['all']['accuracy'],
  'shape_accuracy':m['all'].get('shape_accuracy')})
by_arm={r['arm']:r for r in rows}
for row in rows:
 control_name={'noaux':'no_rl_noaux_control','tail10':'annealed_tail10_control'}[row['control_family']]
 control=by_arm[control_name]
 row['delta_vs_control']={f'pass@{k}':row[f'pass@{k}']-control[f'pass@{k}'] for k in (1,2,5,10,32)}
payload={
 'schema_version':1,
 'status':'complete',
 'protocol':{
  'suite':'ARC-1.5 hard100 plus ARC-2 full120',
  'airv':32,'eval_seed':20260808,'candidate_ranking':'votes',
  'arm_selection':'frozen from dev50; all four treatments reported',
  'full_suite_query_label_selection':False,'later_airv128_trigger':False,
 },
 'rows':rows,
}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/RL_CLEAN_TAIL_FULL_CONFIRMATION_COMPLETE"
echo "[$(date -Is)] RL and clean-tail full-suite confirmation complete"
