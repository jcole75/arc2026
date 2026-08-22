#!/usr/bin/env bash
set -euo pipefail

# Test whether the established generalized GRPO recipe transfers differently
# after matched-control versus annealed conjoint TTT.  This is a prespecified
# 2x2 factorial: both sources receive the identical AdamW-125 update, and no
# source is selected from query accuracy.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint_rl_transfer_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
IDENTITY_RUN="${DRM_IDENTITY_RUN:-$BASE/runs/drm_w2048_strict_identity_prettt_full_eval_20260810}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
CONTROL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms" "$RUN_ROOT/evals" \
  "$RUN_ROOT/torchinductor_cache" "$RUN_ROOT/wandb"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$IDENTITY_RUN/STRICT_IDENTITY_PRETTT_EVAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for conjoint full-suite and strict identity control"
  sleep 60
done

if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$("$PY" - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json, sys
batch = int(json.load(open(sys.argv[1]))["recommended_inference_batch"])
assert batch in {192, 256, 384, 512, 768}, batch
print(batch)
PY_BATCH
)"
fi

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$CONJOINT_RUN/combined_summary.json" \
  "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$IDENTITY_RUN/summary.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$TRAIN_DATA/train/all__inputs.npy" \
  "$TRAIN_DATA/train/all__labels.npy" "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing factorial input: $path" >&2; exit 1; }
done

"$PY" scripts/select_conjoint_rl_transfer_sources.py \
  --summary "$CONJOINT_RUN/combined_summary.json" \
  --output "$RUN_ROOT/selected_sources.json"

eval "$("$PY" - "$RUN_ROOT/selected_sources.json" <<'PY_SOURCES'
import json, shlex, sys
sources={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
for shell_name, arm in (
    ('CONTROL_SOURCE','matched_control'),
    ('CONJOINT_SOURCE','input_denoising_lite_annealed_aux'),
):
    row=sources[arm]
    print(shell_name+'='+shlex.quote(row['checkpoint']))
    print(shell_name+'_CONFIG='+shlex.quote(row['source_config']))
    print(shell_name+'_SHA='+shlex.quote(row['checkpoint_sha256']))
PY_SOURCES
)"

"$PY" - "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" <<'PY_PROVENANCE'
import json, sys
audit=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
assert audit['status']=='pass'
assert audit['adaptation_split']=='train'
assert audit['adaptation_test_set_mode'] is False
assert audit['query_labels_loaded_by_adaptation'] is False
assert audit['train_rows']==758 and audit['test_query_rows']==272
assert manifest['num_aug']==0
assert manifest['task_groups']=={
    'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
    'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
PY_PROVENANCE

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
design=paired 2x2 matched-control/conjoint source by no-RL/identical-RL
source_selection=query-label-free; both sources always retained
control_source=$CONTROL_SOURCE
control_source_sha256=$CONTROL_SOURCE_SHA
conjoint_source=$CONJOINT_SOURCE
conjoint_source_sha256=$CONJOINT_SOURCE_SHA
training_split=758 official support pairs only; dynamic online complete augmentation
query_split=272 official query outputs used only by fixed AIRV-32 evaluation
rl_recipe=prior top-2-selected generalized GRPO AdamW step 125
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
logical_rollouts_per_update=64
local_advantage_coefficient=1.0
generalization_advantage_coefficient=1.0
sft_coefficient=0.25
gradient_boundaries=4
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH selected by label-free throughput screen
primary_metric=full ARC-AGI-2 pass@2 interaction of within-source RL deltas
inference_input_denoising=false
conjoint_rl_sft_input_corruption=false
conjoint_rl_sft_auxiliary_weight=0
EOF

validate_rl_checkpoint() {
  local arm="$1" source="$2" source_sha="$3"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  test -s "$checkpoint" || return 1
  test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$source" "$source_sha" "$RL_STEP" "$TRAIN_DATA" "$arm" <<'PY_VALIDATE_RL'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,expected_sha,step,data_path,arm=sys.argv[1:]
metadata=json.load(open(metadata_path))
assert metadata['load_checkpoint']==source
assert metadata['data_path']==data_path
assert metadata['optimizer']=='adamw'
assert int(metadata['steps'])==int(step)
assert float(metadata['learning_rate'])==1e-6
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(8<<20),b''): h.update(block)
assert h.hexdigest()==expected_sha
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==int(step)
assert int(payload['total_steps'])==int(step)
assert 'model_state_dict' in payload
if arm=='input_denoising_lite_annealed_aux':
    source_payload=torch.load(source,map_location='cpu',weights_only=False)
    source_state=source_payload['model_state_dict']
    trained_state=payload['model_state_dict']
    source_keys={key for key in source_state if 'input_denoiser' in key}
    trained_keys={key for key in trained_state if 'input_denoiser' in key}
    assert source_keys and trained_keys==source_keys
    for key in source_keys:
        assert torch.equal(trained_state[key],source_state[key]),key
PY_VALIDATE_RL
}

train_arm() {
  local arm="$1" source="$2" source_config="$3" source_sha="$4"
  local out="$RUN_ROOT/arms/$arm"
  if validate_rl_checkpoint "$arm" "$source" "$source_sha" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete factorial RL arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete factorial arm: $out" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$source_config" --load-checkpoint "$source" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1.0 --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
  validate_rl_checkpoint "$arm" "$source" "$source_sha"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$RL_STEP" <<'PY_VALIDATE_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
metrics_path=Path(sys.argv[1]); p=json.loads(metrics_path.read_text())
assert p['checkpoint']==sys.argv[2]
assert int(p['step'])==int(sys.argv[3]); m=p['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,32):
        assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
evaluator_dir=metrics_path.parent/'evaluators'/'ARC'
diagnostics=json.loads((evaluator_dir/'candidate_diagnostics.json').read_text())
submission=json.loads((evaluator_dir/'submission.json').read_text())
queries=diagnostics['queries']
assert diagnostics['pass_Ks']==[1,2,5,10,32]
assert len(queries)==272 and len(submission)==220
query_counts=Counter(query['task_group'] for query in queries)
task_counts={group:len({query['task_name'] for query in queries
                       if query['task_group']==group}) for group in query_counts}
assert query_counts=={'arc15_hard100':100,'arc2_full120':172}
assert task_counts=={'arc15_hard100':100,'arc2_full120':120}
assert {query['task_name'] for query in queries}==set(submission)
PY_VALIDATE_METRICS
}

evaluate_arm() {
  local arm="$1" checkpoint="$2" config="$3"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete factorial eval=$arm"
    return
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$config" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  metrics_valid "$metrics" "$checkpoint"
}

train_arm matched_control "$CONTROL_SOURCE" "$CONTROL_SOURCE_CONFIG" \
  "$CONTROL_SOURCE_SHA"
train_arm input_denoising_lite_annealed_aux "$CONJOINT_SOURCE" \
  "$CONJOINT_SOURCE_CONFIG" "$CONJOINT_SOURCE_SHA"

evaluate_arm matched_control "$RUN_ROOT/arms/matched_control/step_$RL_STEP" \
  "$CONTROL_CONFIG"
evaluate_arm input_denoising_lite_annealed_aux \
  "$RUN_ROOT/arms/input_denoising_lite_annealed_aux/step_$RL_STEP" \
  "$CONJOINT_CONFIG"

CONTROL_NO_RL="$CONJOINT_RUN/evals/post_ttt/matched_control/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
CONJOINT_NO_RL="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
SOURCE_REFERENCE="$CONJOINT_RUN/evals/post_ttt/source/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
CLEAN_REFERENCE="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_no_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
CONTROL_RL="$RUN_ROOT/evals/matched_control/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
CONJOINT_RL="$RUN_ROOT/evals/input_denoising_lite_annealed_aux/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
for path in "$CONTROL_NO_RL" "$CONJOINT_NO_RL" "$SOURCE_REFERENCE" \
  "$CLEAN_REFERENCE" "$CONTROL_RL" "$CONJOINT_RL"; do
  test -s "$path" || { echo "missing factorial candidate diagnostics: $path" >&2; exit 1; }
done

"$PY" scripts/analyze_conjoint_rl_interaction.py \
  --control-no-rl "$CONTROL_NO_RL" --control-rl "$CONTROL_RL" \
  --conjoint-no-rl "$CONJOINT_NO_RL" --conjoint-rl "$CONJOINT_RL" \
  --output "$RUN_ROOT/interaction_summary.json" --bootstrap-resamples 10000

# Preserve the newly demonstrated checkpoint-complementarity question. These
# are fixed equal-source-vote replays over each pair's retained top two, not a
# query-label-selected reranker. The materializer verifies grids against their
# candidate hashes and structurally excludes canonical empty predictions.
for stage in no_rl rl; do
  if test "$stage" = no_rl; then
    left="$CONTROL_NO_RL"; right="$CONJOINT_NO_RL"
  else
    left="$CONTROL_RL"; right="$CONJOINT_RL"
  fi
  "$PY" scripts/analyze_heterogeneous_arc_ensemble.py \
    --input "drm/control_${stage}=$left" \
    --input "drm/conjoint_${stage}=$right" \
    --source-top-k 2 --pass-k 1 --pass-k 2 --pass-k 5 --pass-k 10 --pass-k 32 \
    --expected-task-count 220 --expected-query-count 272 \
    --output "$RUN_ROOT/${stage}_top2_ensemble_analysis.json"
  "$PY" scripts/materialize_arc_topk_ensemble.py \
    --input "drm/control_${stage}=$left" \
    --input "drm/conjoint_${stage}=$right" \
    --source-top-k 2 --output-k 2 \
    --output "$RUN_ROOT/${stage}_top2_ensemble_submission.json" \
    --report "$RUN_ROOT/${stage}_top2_ensemble_materialization.json"
done

# Hold the strong source and clean-conjoint reference pools fixed while the
# factorial swaps only the two causally matched no-RL/RL cells. This measures
# whether RL helps the actual complementary-policy ensemble rather than merely
# concentrating modes within one checkpoint.
for stage in no_rl rl; do
  if test "$stage" = no_rl; then
    left="$CONTROL_NO_RL"; right="$CONJOINT_NO_RL"
  else
    left="$CONTROL_RL"; right="$CONJOINT_RL"
  fi
  "$PY" scripts/analyze_heterogeneous_arc_ensemble.py \
    --input "drm/source_reference=$SOURCE_REFERENCE" \
    --input "drm/clean_reference=$CLEAN_REFERENCE" \
    --input "drm/control_${stage}=$left" \
    --input "drm/conjoint_${stage}=$right" \
    --source-top-k 2 --pass-k 1 --pass-k 2 --pass-k 5 --pass-k 10 --pass-k 32 \
    --expected-task-count 220 --expected-query-count 272 \
    --output "$RUN_ROOT/frozen_reference_${stage}_top2_ensemble_analysis.json"
  "$PY" scripts/materialize_arc_topk_ensemble.py \
    --input "drm/source_reference=$SOURCE_REFERENCE" \
    --input "drm/clean_reference=$CLEAN_REFERENCE" \
    --input "drm/control_${stage}=$left" \
    --input "drm/conjoint_${stage}=$right" \
    --source-top-k 2 --output-k 2 \
    --output "$RUN_ROOT/frozen_reference_${stage}_top2_ensemble_submission.json" \
    --report "$RUN_ROOT/frozen_reference_${stage}_top2_ensemble_materialization.json"
done

"$PY" - "$RUN_ROOT" <<'PY_ENSEMBLE_INTERACTION'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows={}; frozen_reference_rows={}
for stage in ('no_rl','rl'):
    analysis=json.load(open(root/f'{stage}_top2_ensemble_analysis.json'))
    materialized=json.load(open(root/f'{stage}_top2_ensemble_materialization.json'))
    primary=analysis['ensemble_metrics']['equal_source_vote']['pass']
    replay={key:value['evaluator_task_macro'] for key,value in primary.items()}
    materialized_pass={
        key:value['evaluator_task_macro']
        for key,value in materialized['posthoc_metrics']['combined']['pass'].items()
    }
    assert materialized_pass['pass@1']==replay['pass@1']
    assert materialized_pass['pass@2']==replay['pass@2']
    assert materialized['task_count']==220 and materialized['query_count']==272
    assert materialized['empty_selected_grid_count']==0
    rows[stage]={
        'equal_source_vote_pass':replay,
        'retained_top2_union_oracle':analysis['oracle']['retained_candidate_union'],
        'materialized_pass':materialized_pass,
        'artifact_validity':materialized['artifact_validity'],
    }
    frozen_analysis=json.load(open(
        root/f'frozen_reference_{stage}_top2_ensemble_analysis.json'
    ))
    frozen_materialized=json.load(open(
        root/f'frozen_reference_{stage}_top2_ensemble_materialization.json'
    ))
    frozen_primary=frozen_analysis['ensemble_metrics']['equal_source_vote']['pass']
    frozen_replay={
        key:value['evaluator_task_macro'] for key,value in frozen_primary.items()
    }
    frozen_materialized_pass={
        key:value['evaluator_task_macro']
        for key,value in frozen_materialized['posthoc_metrics']['combined']['pass'].items()
    }
    assert frozen_materialized_pass['pass@1']==frozen_replay['pass@1']
    assert frozen_materialized_pass['pass@2']==frozen_replay['pass@2']
    assert frozen_materialized['task_count']==220
    assert frozen_materialized['query_count']==272
    assert frozen_materialized['empty_selected_grid_count']==0
    frozen_reference_rows[stage]={
        'equal_source_vote_pass':frozen_replay,
        'retained_top2_union_oracle':frozen_analysis['oracle']['retained_candidate_union'],
        'materialized_pass':frozen_materialized_pass,
        'artifact_validity':frozen_materialized['artifact_validity'],
    }
summary={
    'format_version':1,
    'status':'complete',
    'design':'matched control+conjoint retained-top2 ensemble before versus after identical RL',
    'ranking':'prespecified label-blind equal_source_vote_nonempty',
    'no_rl':rows['no_rl'],
    'rl':rows['rl'],
    'rl_minus_no_rl':{
        key:rows['rl']['equal_source_vote_pass'][key]-rows['no_rl']['equal_source_vote_pass'][key]
        for key in rows['no_rl']['equal_source_vote_pass']
    },
    'frozen_reference_design':(
        'source+clean-conjoint held fixed; matched control+annealed cells '
        'replaced by their identical-RL descendants'
    ),
    'frozen_reference_no_rl':frozen_reference_rows['no_rl'],
    'frozen_reference_rl':frozen_reference_rows['rl'],
    'frozen_reference_rl_minus_no_rl':{
        key:(frozen_reference_rows['rl']['equal_source_vote_pass'][key]
             -frozen_reference_rows['no_rl']['equal_source_vote_pass'][key])
        for key in frozen_reference_rows['no_rl']['equal_source_vote_pass']
    },
    'promotion_gate':'report ensemble pass@2 and retained-union coverage; no query-label selection',
}
(root/'ensemble_interaction_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_ENSEMBLE_INTERACTION

touch "$RUN_ROOT/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"
echo "[$(date -Is)] conjoint-by-RL factorial complete: $RUN_ROOT/interaction_summary.json"
