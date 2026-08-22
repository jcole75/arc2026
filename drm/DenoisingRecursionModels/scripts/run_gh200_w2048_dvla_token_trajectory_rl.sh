#!/usr/bin/env bash
set -euo pipefail

# dVLA-RL-inspired ablation for DRM.  The sampled remasking/position order is
# retained as trajectory dynamics, but its Plackett--Luce likelihood receives
# no policy gradient.  A four-boundary arm is compute matched to the established
# joint token/position factorial; a sixteen-boundary arm tests the complete DRM
# denoising path.  Both matched-control and conjoint sources are always run.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_dvla_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_dvla_token_trajectory_rl_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
CONTROL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms" "$RUN_ROOT/evals" \
  "$RUN_ROOT/torchinductor_cache" "$RUN_ROOT/wandb"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another dVLA token-trajectory launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

preflight_checks() {
  bash -n scripts/run_gh200_w2048_dvla_token_trajectory_rl.sh
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_train_drm_rl.py::test_collect_rollout_decouples_lightning_rewards_across_views \
    tests/test_train_drm_rl.py::test_fixed_raster_launcher_decomposes_position_loss_and_order \
    tests/test_train_drm_rl.py::test_dvla_launcher_is_token_only_and_full_path_matched
}

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then
  preflight_checks
  exit 0
fi

# This is deliberately not another live marker waiter.  Launch it from the
# serialized queue only after the prespecified joint-policy factorial finishes.
test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" || {
  echo "dVLA token-trajectory ablation is not eligible until the conjoint RL factorial completes" >&2
  exit 75
}

for path in \
  "$CONJOINT_RUN/combined_summary.json" \
  "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$FACTORIAL_RUN/selected_sources.json" \
  "$FACTORIAL_RUN/interaction_summary.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$TRAIN_DATA/train/all__inputs.npy" \
  "$TRAIN_DATA/train/all__labels.npy" \
  "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing dVLA ablation input: $path" >&2; exit 1; }
done

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCES'
import json,shlex,sys
sources={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
for shell_name,arm in (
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
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json" <<'PY_PROVENANCE'
import json,sys
audit=json.load(open(sys.argv[1])); train=json.load(open(sys.argv[2])); evaluation=json.load(open(sys.argv[3]))
assert audit['status']=='pass' and audit['adaptation_split']=='train'
assert audit['adaptation_test_set_mode'] is False
assert audit['query_labels_loaded_by_adaptation'] is False
assert audit['train_rows']==758 and audit['test_query_rows']==272
expected={
  'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
  'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['num_aug']==0 and train['task_groups']==expected
assert evaluation['num_aug']==32 and evaluation['task_groups']==expected
PY_PROVENANCE

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
design=dVLA-RL-inspired token-only denoising-trajectory ablation on both matched sources
paper_transfer=sampled remasking is non-differentiable dynamics; optimize token transitions only
drm_difference=DRM is non-monotonic, so every selected token transition including revisions is scored
control_source=$CONTROL_SOURCE
control_source_sha256=$CONTROL_SOURCE_SHA
conjoint_source=$CONJOINT_SOURCE
conjoint_source_sha256=$CONJOINT_SOURCE_SHA
training_split=758 official support pairs only; dynamic online complete augmentation
query_split=272 official query outputs used only by fixed AIRV-32 evaluation
variants=token_only_gb4 token_only_gb16
position_coefficient=0
position_order=sampled Plackett-Luce trajectory dynamics
gradient_boundaries=4 compute-matched and 16 complete trajectory
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
logical_rollouts_per_update=64
sft_coefficient=0.25
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
selection=none; all four source-by-horizon arms receive full AIRV-32 evaluation
EOF

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  preflight_checks
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

validate_rl_checkpoint() {
  local arm="$1" source="$2" source_sha="$3" boundaries="$4"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$source" "$source_sha" "$boundaries" "$TRAIN_DATA" <<'PY_VALIDATE_RL'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,expected_sha,boundaries,data_path=sys.argv[1:]
metadata=json.load(open(metadata_path))
assert metadata['load_checkpoint']==source and metadata['data_path']==data_path
assert metadata['optimizer']=='adamw' and int(metadata['steps'])==125
assert float(metadata['learning_rate'])==1e-6
assert float(metadata['position_coef'])==0.0
assert int(metadata['gradient_boundaries'])==int(boundaries)
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(8<<20),b''): h.update(block)
assert h.hexdigest()==expected_sha
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==125 and int(payload['total_steps'])==125
assert 'model_state_dict' in payload
PY_VALIDATE_RL
}

train_arm() {
  local source_arm="$1" source="$2" source_config="$3" source_sha="$4" boundaries="$5"
  local arm="${source_arm}_token_only_gb${boundaries}"
  local out="$RUN_ROOT/arms/$arm"
  if validate_rl_checkpoint "$arm" "$source" "$source_sha" "$boundaries" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete dVLA arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete dVLA arm: $out" >&2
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
      --position-coef 0 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries "$boundaries" --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
  validate_rl_checkpoint "$arm" "$source" "$source_sha" "$boundaries"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" <<'PY_VALIDATE_METRICS'
import json,math,sys
p=json.load(open(sys.argv[1])); assert p['checkpoint']==sys.argv[2]
assert int(p['step'])==125; m=p['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,32): assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_VALIDATE_METRICS
}

evaluate_arm() {
  local arm="$1" checkpoint="$2" config="$3"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete dVLA eval=$arm"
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

for boundaries in 4 16; do
  train_arm matched_control "$CONTROL_SOURCE" "$CONTROL_SOURCE_CONFIG" \
    "$CONTROL_SOURCE_SHA" "$boundaries"
  train_arm input_denoising_lite_annealed_aux "$CONJOINT_SOURCE" \
    "$CONJOINT_SOURCE_CONFIG" "$CONJOINT_SOURCE_SHA" "$boundaries"
done

for boundaries in 4 16; do
  evaluate_arm "matched_control_token_only_gb${boundaries}" \
    "$RUN_ROOT/arms/matched_control_token_only_gb${boundaries}/step_$RL_STEP" \
    "$CONTROL_CONFIG"
  evaluate_arm "input_denoising_lite_annealed_aux_token_only_gb${boundaries}" \
    "$RUN_ROOT/arms/input_denoising_lite_annealed_aux_token_only_gb${boundaries}/step_$RL_STEP" \
    "$CONJOINT_CONFIG"
done

CONTROL_NO_RL="$CONJOINT_RUN/evals/post_ttt/matched_control/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
CONJOINT_NO_RL="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
for boundaries in 4 16; do
  "$PY" scripts/analyze_conjoint_rl_interaction.py \
    --control-no-rl "$CONTROL_NO_RL" \
    --control-rl "$RUN_ROOT/evals/matched_control_token_only_gb${boundaries}/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --conjoint-no-rl "$CONJOINT_NO_RL" \
    --conjoint-rl "$RUN_ROOT/evals/input_denoising_lite_annealed_aux_token_only_gb${boundaries}/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/interaction_gb${boundaries}.json" \
    --bootstrap-resamples 10000
done

"$PY" - "$RUN_ROOT" "$FACTORIAL_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,factorial=map(Path,sys.argv[1:])
rows=[]
for boundaries in (4,16):
  for source in ('matched_control','input_denoising_lite_annealed_aux'):
    arm=f'{source}_token_only_gb{boundaries}'
    p=root/'evals'/arm/'airv32'/'step_125'/'metrics.json'
    x=json.loads(p.read_text()); m=x['metrics']
    rows.append({'arm':arm,'source':source,'gradient_boundaries':boundaries,
      **{f'{group}_pass@{k}':m[f'ARC/{group}/pass@{k}']
         for group in ('arc15_hard100','arc2_full120') for k in (1,2,5,10,32)},
      'cell_accuracy':m['all']['accuracy'],
      'shape_accuracy':m['all'].get('shape_accuracy')})
summary={
  'protocol':'dVLA-RL-inspired token-only sampled denoising trajectory',
  'position_policy_gradient':False,
  'all_selected_token_transitions_scored':True,
  'query_selected_arm':False,
  'rows':rows,
  'interactions':{
    f'gb{k}':json.loads((root/f'interaction_gb{k}.json').read_text()) for k in (4,16)
  },
  'joint_policy_factorial':json.loads((factorial/'interaction_summary.json').read_text()),
}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/DVLA_TOKEN_TRAJECTORY_RL_COMPLETE"
echo "[$(date -Is)] dVLA token-trajectory ablation complete"
