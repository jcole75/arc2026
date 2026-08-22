#!/usr/bin/env bash
set -euo pipefail

# Paper-closer continuous-time GRPO pilot. Every denoising step contributes a
# scalar committed-grid potential difference, but only four uniformly sampled
# hidden-state boundaries are retained for gradient replay. Running rewards are
# normalized jointly over group and time; terminal rewards are normalized
# separately, exactly following the discrete Algorithm-2 estimator at one
# on-policy update per rollout batch.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_continuous_time_rtg_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
TRAJECTORY_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_trajectory_delta_rl_20260809"
CTRL_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_ctrl_subsample_rl_20260809"
UDM_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_udm_grpo_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_continuous_time_rtg_rl_20260809}"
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
  echo "This prespecified pilot requires DRM_RL_STEPS=200; got $RL_STEPS" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Remain behind the complete existing queue. By this point both component
# experiments are necessarily complete and their gate can be evaluated.
while ! test -f "$UDM_RUN/UDM_GRPO_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for UDM-GRPO and prior serialized RL queue"
  sleep 60
done

test -s "$TRAJECTORY_RUN/summary.json"
test -s "$CTRL_RUN/summary.json"
"$PY" - "$TRAJECTORY_RUN/summary.json" "$CTRL_RUN/summary.json" \
  "$RUN_ROOT/component_gate.json" <<'PY_GATE'
import json,sys
from pathlib import Path

trajectory_path,ctrl_path,output=map(Path,sys.argv[1:])
trajectory=json.loads(trajectory_path.read_text())
ctrl=json.loads(ctrl_path.read_text())

def rank(row):
    return tuple(float(row[key]) for key in (
        'pass@2','pass@1','pass@5','pass@10','cell_accuracy'
    ))

rows={}
for name,summary in (('trajectory_delta',trajectory),('random_boundary',ctrl)):
    winner=summary['winner']
    control=summary['baselines']['control']
    healthy=(
        float(winner['pass@2']) >= float(control['pass@2'])
        and rank(winner) >= rank(control)
    )
    rows[name]={
        'healthy':healthy,
        'criterion':'no pass@2 regression and noninferior lexicographic exact rank',
        'winner':winner,
        'control':control,
        'winner_rank':rank(winner),
        'control_rank':rank(control),
    }
payload={
    'run':all(row['healthy'] for row in rows.values()),
    'components':rows,
}
output.write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
PY_GATE

RUN_GATE="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["run"] else "false")' "$RUN_ROOT/component_gate.json")"
if test "$RUN_GATE" != true; then
  touch "$RUN_ROOT/CONTINUOUS_TIME_RTG_SKIPPED"
  echo "[$(date -Is)] continuous-time RTG skipped by prespecified component gate"
  exit 0
fi

if ! test -f "$RUN_ROOT/CONTINUOUS_TIME_RTG_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_train_drm_rl.py tests/test_drm_rl.py \
    -k 'continuous_time or random_boundary'
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py
  bash -n scripts/run_gh200_w2048_continuous_time_rtg_rl.sh
  touch "$RUN_ROOT/CONTINUOUS_TIME_RTG_PREFLIGHT_COMPLETE"
fi

test -s "$SOURCE_CONFIG"
test -s "$SOURCE_CHECKPOINT"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"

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
protocol=continuous-time group-and-time normalized reward-to-go with random boundary subsampling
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
rl_gradient_boundary_selection=random_uniform_all
rl_continuous_time_rtg_coef=1.0
rl_running_reward=adjacent full-step committed-grid potential difference
rl_running_normalization=group and time per transformed prompt
rl_terminal_normalization=group per transformed prompt
rl_policy_epochs=1
rl_reference_regularizer=SFT coefficient 0.25, not path-space KL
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
assert m['algorithm']=='continuous-time group-and-time normalized reward-to-go'
assert m['gradient_boundary_selection']=='random_uniform_all'
assert int(m['gradient_boundaries'])==4
assert int(m['boundary_generator_seed'])==int(seed)+5_000_003
assert float(m['continuous_time_rtg_coef'])==1.0
assert int(m['policy_epochs'])==1 and m['token_objective']=='reinforce'
assert m['continuous_time_normalization']=='running_over_group_and_time_terminal_over_group_per_prompt_view'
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

if ! test -f "$RUN_ROOT/CONTINUOUS_TIME_RTG_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke"
  rm -rf "$smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name continuous_time_rtg_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --continuous-time-rtg-coef 1.0 --optimizer adam_atan2 \
      --learning-rate "$RL_LR" --sft-coef 0.25 --position-coef 1.0 \
      --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform_all --checkpoint-interval 1 \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --disable-compile --wandb-mode disabled
  test -s "$smoke/step_1"
  "$PY" - "$smoke/rl_run.json" <<'PY_SMOKE'
import json,sys
x=json.load(open(sys.argv[1]))
assert float(x['continuous_time_rtg_coef'])==1.0
assert x['gradient_boundary_selection']=='random_uniform_all'
PY_SMOKE
  rm -f "$smoke/step_1"
  touch "$RUN_ROOT/CONTINUOUS_TIME_RTG_CUDA_SMOKE_COMPLETE"
fi

if ! validate_checkpoint "$RUN_ROOT/arm/step_$RL_STEPS" "$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
  if test -e "$RUN_ROOT/arm/rl_run.json"; then
    echo "incomplete continuous-time RTG arm exists; refusing to overwrite" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_continuous_time_rtg_g4_v2_b8_s200_seed820081 \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode full --continuous-time-rtg-coef 1.0 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform_all --checkpoint-interval 25 \
      --checkpoint-keep 8 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --disable-compile --wandb-project ARC-2026-DRM-RL
fi
for step in "${MILESTONES[@]}"; do
  validate_checkpoint "$RUN_ROOT/arm/step_$step" "$step" "$RL_STEPS"
  evaluate_one 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$TRAJECTORY_RUN" "$CTRL_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,prior,trajectory,ctrl=map(Path,sys.argv[1:]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'continuous_time_rtg','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
summary={
 'protocol':'full-step potential differences; group-and-time running normalization; separate terminal normalization; four random replay boundaries',
 'policy_estimator':'one-epoch on-policy specialization of continuous-time GRPO Algorithm 2',
 'reference_regularization':'SFT 0.25 anchor, not paper path-space KL',
 'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
 'rows':rows,'winner':winner,
 'baselines':{
   'control':json.loads((prior/'airv32_summary.json').read_text())['control'],
   'trajectory_delta_winner':json.loads((trajectory/'summary.json').read_text())['winner'],
   'random_boundary_winner':json.loads((ctrl/'winner.json').read_text()),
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

touch "$RUN_ROOT/CONTINUOUS_TIME_RTG_RL_COMPLETE"
echo "[$(date -Is)] continuous-time RTG RL complete winner_step=$WIN_STEP"
