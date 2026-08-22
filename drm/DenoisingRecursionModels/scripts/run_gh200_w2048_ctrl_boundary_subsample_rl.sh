#!/usr/bin/env bash
set -euo pipefail

# Continuous-time-RL-motivated boundary subsampling ablation. The only policy
# change from the original generalized scalar GRPO arm is drawing four replay
# boundaries uniformly without replacement on every update. A dedicated CPU
# RNG preserves the original rollout stream exactly.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_ctrl_subsample_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
DISPO_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_dispo_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_ctrl_subsample_rl_20260809}"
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
MILESTONES=(25 50 75 100 125 150 175 200)

if test "$RL_STEPS" -ne 200; then
  echo "This prespecified ablation requires DRM_RL_STEPS=200; got $RL_STEPS" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Stay strictly behind the existing serialized research queue.
while ! test -f "$DISPO_RUN/DISPO_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for DiSPO fixed-state RL pilot"
  sleep 60
done

if ! test -f "$RUN_ROOT/CTRL_SUBSAMPLE_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_train_drm_rl.py tests/test_drm_rl.py \
    -k 'random_boundary or rejects_unknown_boundary or sampler'
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py
  bash -n scripts/run_gh200_w2048_ctrl_boundary_subsample_rl.sh
  touch "$RUN_ROOT/CTRL_SUBSAMPLE_PREFLIGHT_COMPLETE"
fi

test -s "$SOURCE_CONFIG"
test -s "$SOURCE_CHECKPOINT"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"
test -s "$PRIOR_RUN/winner.json"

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
protocol=matched generalized scalar GRPO with unbiased uniform-without-replacement replay-boundary subsampling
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
rl_gradient_boundaries=4
rl_gradient_boundary_selection=random_uniform
rl_rollout_seed=$((RL_SEED + 1000003))
rl_boundary_seed=$((RL_SEED + 5000003))
rl_seed=$RL_SEED
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
paper=https://arxiv.org/abs/2607.14522
EOF

validate_checkpoint() {
  local checkpoint="$1" step="$2" total="$3"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$total" "$RL_SEED" <<'PY_CHECKPOINT'
import json,sys,torch
checkpoint,metadata_path,source,step,total,seed=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='mask-aware group-relative REINFORCE'
assert m['gradient_boundary_selection']=='random_uniform'
assert int(m['gradient_boundaries'])==4
assert int(m['boundary_generator_seed'])==int(seed)+5_000_003
assert int(m['policy_epochs'])==1 and m['token_objective']=='reinforce'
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

# Exercise the exact width-2048 path before committing to the full arm. The
# resulting model file is deleted after validation to avoid wasting NFS space.
if ! test -f "$RUN_ROOT/CTRL_SUBSAMPLE_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke"
  rm -rf "$smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name ctrl_subsample_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --local-advantage-coef 1.0 --generalization-advantage-coef 0.0 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform --checkpoint-interval 1 \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --disable-compile --wandb-mode disabled
  test -s "$smoke/step_1"
  "$PY" - "$smoke/rl_run.json" "$RL_SEED" <<'PY_SMOKE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['gradient_boundary_selection']=='random_uniform'
assert int(x['boundary_generator_seed'])==int(sys.argv[2])+5_000_003
PY_SMOKE
  rm -f "$smoke/step_1"
  touch "$RUN_ROOT/CTRL_SUBSAMPLE_CUDA_SMOKE_COMPLETE"
fi

if ! validate_checkpoint "$RUN_ROOT/arm/step_$RL_STEPS" "$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
  if test -e "$RUN_ROOT/arm/rl_run.json"; then
    echo "incomplete random-boundary arm exists; refusing to overwrite" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_ctrl_subsample4_g4_v2_b8_s200_seed820081 \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode full --local-advantage-coef 1.0 \
      --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform --checkpoint-interval 25 \
      --checkpoint-keep 8 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --disable-compile --wandb-project ARC-2026-DRM-RL
fi
for step in "${MILESTONES[@]}"; do
  validate_checkpoint "$RUN_ROOT/arm/step_$step" "$step" "$RL_STEPS"
  evaluate_one 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,prior=map(Path,sys.argv[1:]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'random_uniform_boundary4','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
summary={
 'protocol':'uniform-without-replacement four-boundary replay; otherwise matched generalized scalar GRPO',
 'estimator':'unbiased for the mean policy surrogate over eligible replay boundaries 1..T-1',
 'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
 'rows':rows,'winner':winner,
 'baselines':{
   'control':json.loads((prior/'airv32_summary.json').read_text())['control'],
   'fixed_even_boundary_winner':json.loads((prior/'winner.json').read_text()),
 }}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

WIN_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WIN_CHECKPOINT="$RUN_ROOT/arm/step_$WIN_STEP"
evaluate_one 128 "$WIN_CHECKPOINT" "$WIN_STEP"

eval "$("$PY" - "$PRIOR_RUN/winner.json" <<'PY_FIXED_WINNER'
import json,shlex,sys
x=json.load(open(sys.argv[1]))
print('FIXED_ARM='+shlex.quote(x['arm']))
print('FIXED_STEP='+shlex.quote(str(x['rl_step'])))
PY_FIXED_WINNER
)"
for views in 32 128; do
  control="$PRIOR_RUN/evals/random_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json"
  fixed="$PRIOR_RUN/evals/random_$FIXED_ARM/airv$views/step_$FIXED_STEP/evaluators/ARC/candidate_diagnostics.json"
  treatment="$RUN_ROOT/evals/random/airv$views/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json"
  "$PY" scripts/compare_arc_candidate_ranks.py --control "$control" \
    --treatment "$treatment" --output "$RUN_ROOT/control_vs_winner_airv$views.json"
  "$PY" scripts/compare_arc_candidate_ranks.py --control "$fixed" \
    --treatment "$treatment" --output "$RUN_ROOT/fixed_vs_random_boundary_airv$views.json"
done

# Preserve only the selected and final model files after every milestone has
# been evaluated. Metrics, candidate pools, configs, and run metadata remain.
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

touch "$RUN_ROOT/CTRL_SUBSAMPLE_RL_COMPLETE"
echo "[$(date -Is)] random-uniform boundary-subsampling RL complete winner_step=$WIN_STEP"
