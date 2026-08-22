#!/usr/bin/env bash
set -euo pipefail

# UDM-GRPO-inspired ARC pilot: sample the terminal clean grid with the deployed
# DRM rollout, reconstruct pretraining-aligned masked states from that grid,
# and advantage-weight its clean-completion likelihood at three scheduler-
# selected noise states. Serialized after every previously queued RL arm.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_udm_grpo_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
CTRL_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_ctrl_subsample_rl_20260809"
UDM_CONTROL_RUN="${DRM_UDM_CONTROL_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_grpo_rl_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_grpo_rl_20260809}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$CTRL_RUN/CTRL_SUBSAMPLE_RL_COMPLETE}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-200}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-8}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
AUGMENTATION_VIEWS="${DRM_RL_AUGMENTATION_VIEWS:-2}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-820081}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
DIPOD_COEF="${DRM_ON_POLICY_ELBO_COEF:-0}"
DIPOD_MASK_SAMPLES="${DRM_ON_POLICY_ELBO_MASK_SAMPLES:-3}"
DIPOD_TIMESTEP_REGION="${DRM_ON_POLICY_ELBO_TIMESTEP_REGION:-high_noise}"
UDM_TIMESTEP_REGION="${DRM_UDM_TIMESTEP_REGION:-high_noise}"
ARM_LABEL="${DRM_UDM_ARM_LABEL:-udm_grpo_highnoise3}"
COMPLETE_MARKER="${DRM_UDM_COMPLETE_MARKER:-UDM_GRPO_RL_COMPLETE}"
MILESTONES=(25 50 75 100 125 150 175 200)

if test "$RL_STEPS" -ne 200; then
  echo "This prespecified pilot requires DRM_RL_STEPS=200; got $RL_STEPS" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
  sleep 60
done

if ! test -f "$RUN_ROOT/UDM_GRPO_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_train_drm_rl.py tests/test_drm_rl.py \
    -k 'udm or completion_action'
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py
  bash -n scripts/run_gh200_w2048_udm_grpo_rl.sh
  touch "$RUN_ROOT/UDM_GRPO_PREFLIGHT_COMPLETE"
fi

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$PRIOR_RUN/winner.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''):
        h.update(chunk)
print(h.hexdigest())
PY_SHA
)"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
protocol=UDM-GRPO-inspired final-clean-grid action on forward-reconstructed scheduler-selected states
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
udm_action=final_sampled_clean_grid
udm_state_source=forward_masking_of_final_sample
udm_mask_samples=3
udm_timestep_region=$UDM_TIMESTEP_REGION
udm_reference_kl=omitted_in_bounded_arc_pilot
udm_explicit_position_gradient=false
udm_explicit_entropy_bonus=false
on_policy_elbo_coefficient=$DIPOD_COEF
on_policy_elbo_mask_samples=$DIPOD_MASK_SAMPLES
on_policy_elbo_timestep_region=$DIPOD_TIMESTEP_REGION
on_policy_elbo_advantage_weighting=none
on_policy_elbo_reference_refresh=every_rollout_batch
sft_coefficient=0.25
rl_seed=$RL_SEED
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
paper=https://arxiv.org/abs/2604.18518
EOF

validate_checkpoint() {
  local checkpoint="$1" step="$2" total="$3"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$total" "$DIPOD_COEF" \
    "$DIPOD_MASK_SAMPLES" "$DIPOD_TIMESTEP_REGION" \
    "$UDM_TIMESTEP_REGION" <<'PY_CHECKPOINT'
import json,sys,torch
checkpoint,metadata_path,source,step,total,dipod_coef,dipod_samples,dipod_region,udm_region=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
expected=(
    'DiPOD-stabilized forward-reconstructed final-action group-relative policy optimization'
    if float(dipod_coef)>0 else
    'forward-reconstructed final-action group-relative policy optimization'
)
assert m['algorithm']==expected
assert m['token_objective']=='udm_grpo'
assert int(m['policy_epochs'])==1
assert int(m['udm_mask_samples'])==3
assert m['udm_timestep_region']==udm_region
assert m['udm_action']=='final_sampled_clean_grid'
assert m['udm_state_source']=='forward_masking_of_final_sample'
assert m['udm_reference_kl']=='omitted_in_bounded_arc_pilot'
assert float(m['on_policy_elbo_coef'])==float(dipod_coef)
assert int(m['on_policy_elbo_mask_samples'])==int(dipod_samples)
assert m['on_policy_elbo_timestep_region']==dipod_region
assert m['on_policy_elbo_advantage_weighting']=='none'
assert m['on_policy_elbo_reference_refresh']=='every_rollout_batch'
assert float(m['position_coef'])==0 and float(m['entropy_coef'])==0
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==int(total)
assert 'model_state_dict' in x
PY_CHECKPOINT
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); m=x['metrics']
for k in (1,2,5,10,views):
    assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local views="$1" checkpoint="$2" step="$3"
  local out="$RUN_ROOT/evals/random/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if ! test -f "$RUN_ROOT/UDM_GRPO_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke"
  rm -rf "$smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name udm_grpo_width2048_smoke --steps 1 --prompt-batch-size 2 \
      --group-size 2 --augmentation-views 1 --local-advantage-coef 1.0 \
      --generalization-advantage-coef 0.0 --token-objective udm_grpo \
      --udm-mask-samples 3 --udm-timestep-region "$UDM_TIMESTEP_REGION" \
      --on-policy-elbo-coef "$DIPOD_COEF" \
      --on-policy-elbo-mask-samples "$DIPOD_MASK_SAMPLES" \
      --on-policy-elbo-timestep-region "$DIPOD_TIMESTEP_REGION" \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 1 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  test -s "$smoke/step_1"
  "$PY" - "$smoke/rl_run.json" "$DIPOD_COEF" \
    "$UDM_TIMESTEP_REGION" <<'PY_SMOKE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['token_objective']=='udm_grpo' and x['udm_timestep_region']==sys.argv[3]
assert float(x['on_policy_elbo_coef'])==float(sys.argv[2])
PY_SMOKE
  rm -f "$smoke/step_1"
  touch "$RUN_ROOT/UDM_GRPO_CUDA_SMOKE_COMPLETE"
fi

if ! validate_checkpoint "$RUN_ROOT/arm/step_$RL_STEPS" "$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
  if test -e "$RUN_ROOT/arm/rl_run.json"; then
    echo "incomplete UDM-GRPO arm exists; refusing to overwrite" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name "drm_w2048_ttt5k_${ARM_LABEL}_g4_v2_b8_s200_seed820081" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode full --local-advantage-coef 1.0 \
      --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --token-objective udm_grpo \
      --udm-mask-samples 3 --udm-timestep-region "$UDM_TIMESTEP_REGION" \
      --on-policy-elbo-coef "$DIPOD_COEF" \
      --on-policy-elbo-mask-samples "$DIPOD_MASK_SAMPLES" \
      --on-policy-elbo-timestep-region "$DIPOD_TIMESTEP_REGION" \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 1 \
      --checkpoint-interval 25 --checkpoint-keep 8 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
fi
for step in "${MILESTONES[@]}"; do
  validate_checkpoint "$RUN_ROOT/arm/step_$step" "$step" "$RL_STEPS"
  evaluate_one 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$CTRL_RUN" "$UDM_CONTROL_RUN" "$ARM_LABEL" \
  "$DIPOD_COEF" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,prior,ctrl,udm=map(Path,sys.argv[1:5]); label=sys.argv[5]; dipod=float(sys.argv[6]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':label,'rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
summary={
 'protocol':(
   'UDM-GRPO plus DiPOD on-policy unweighted denoising ELBO'
   if dipod>0 else
   'final clean candidate as action at three forward-reconstructed scheduler-selected states'
 ),
 'on_policy_elbo_coefficient':dipod,
 'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
 'rows':rows,'winner':winner,
 'baselines':{
   'control':json.loads((prior/'airv32_summary.json').read_text())['control'],
   'fixed_boundary_scalar_winner':json.loads((prior/'winner.json').read_text()),
   'random_boundary_winner':json.loads((ctrl/'winner.json').read_text()),
   **({
       'udm_grpo_winner':json.loads((udm/'winner.json').read_text())
     } if udm != root and (udm/'winner.json').is_file() else {}),
 }}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

WIN_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WIN_CHECKPOINT="$RUN_ROOT/arm/step_$WIN_STEP"
evaluate_one 128 "$WIN_CHECKPOINT" "$WIN_STEP"

for views in 32 128; do
  control="$PRIOR_RUN/evals/random_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json"
  treatment="$RUN_ROOT/evals/random/airv$views/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json"
  "$PY" scripts/compare_arc_candidate_ranks.py --control "$control" \
    --treatment "$treatment" --output "$RUN_ROOT/control_vs_winner_airv$views.json"
done

"$PY" - "$RUN_ROOT" "$WIN_STEP" "$RL_STEPS" <<'PY_PRUNE'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); keep={int(sys.argv[2]),int(sys.argv[3])}; removed=[]
for path in sorted((root/'arm').glob('step_*')):
    step=int(path.name.split('_')[-1])
    if step not in keep and path.is_file():
        removed.append({'step':step,'path':str(path),'bytes':path.stat().st_size})
        path.unlink()
(root/'checkpoint_pruning.json').write_text(json.dumps({
    'kept_steps':sorted(keep),'removed':removed,
    'removed_bytes':sum(row['bytes'] for row in removed),
},indent=2)+'\n')
PY_PRUNE

touch "$RUN_ROOT/$COMPLETE_MARKER"
echo "[$(date -Is)] $ARM_LABEL pilot complete winner_step=$WIN_STEP marker=$COMPLETE_MARKER"
