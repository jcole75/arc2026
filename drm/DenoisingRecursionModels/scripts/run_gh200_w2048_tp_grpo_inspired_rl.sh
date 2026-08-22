#!/usr/bin/env bash
set -euo pipefail

# TP-GRPO-inspired retained-boundary credit for categorical DRM. This is a
# matched two-arm screen: adjacent greedy-completion reward changes alone versus
# those same changes with sign-defined turning-point aggregation. It is not
# called exact TP-GRPO because the baseline is a cached one-shot greedy fill at
# four stratified DRM boundaries, not a full deterministic ODE suffix at every
# diffusion step.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_tp_grpo_inspired_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="$BASE/runs/drm_w2048_step1600k_ttt5k_passk_mc_critic_rl_20260810"
PRIOR_RL="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
PRIOR_EGSPO="$BASE/runs/drm_w2048_step1600k_ttt5k_egspo_sa_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_tp_grpo_inspired_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(50 100 150 200)
ARMS=(adjacent_one_shot turning_point_one_shot)
EVAL_BATCH=192
EVAL_SEED=20260808
RL_SEED=820082

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/PASSK_MC_CRITIC_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for Monte-Carlo Pass@4 critic predecessor"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'turning_point or stepwise'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_tp_grpo_inspired_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
print(h.hexdigest())
PY_SHA
)"

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
paper=https://arxiv.org/abs/2602.06422
protocol=adjacent retained-boundary one-shot reward control versus TP-GRPO-inspired turning-point aggregation
fidelity=bounded categorical adaptation; not full ODE-suffix TP-GRPO
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
completion_baseline=current-policy greedy one-shot fill of all masked cells
boundary_sampling=four batch-shared stratified samples over all 16 DRM actions
turning_point_rule=previous local opposes global; current aligns global and remaining terminal trend
turning_point_reward=terminal minus current greedy completion
adjacent_reward=next greedy completion minus current; terminal closes final interval
replacement_coefficient=1
initial_aligned_rule=enabled only in turning-point arm
rl_steps=200
rl_prompt_batch=8
rl_group_size=4
rl_augmentation_views=2
rl_learning_rate=1e-6
rl_optimizer=adam_atan2
sft_coefficient=0.25
position_coefficient=1
entropy_coefficient=0.001
seed=$RL_SEED
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
confirmation=conditional AIRV128 only if turning-point winner beats adjacent and scalar controls on pass@2
EOF

validate_checkpoint() {
  local arm="$1" checkpoint="$2" step="$3"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$arm" "$step" "$SOURCE_CHECKPOINT" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,meta_path,arm,step,source=sys.argv[1:]
m=json.load(open(meta_path))
assert m['load_checkpoint']==source
assert m['stepwise_credit_mode']==arm
assert float(m['stepwise_advantage_coef'])==1
assert m['gradient_boundary_selection']=='stratified_uniform_all'
assert int(m['gradient_boundaries'])==4
assert m['stepwise_completion_baseline'].endswith('not_full_ode_suffix')
assert m['stepwise_latent_progress_diagnostic'].startswith('spatial_mean_')
assert bool(m['turning_point_include_initial_aligned']) == (arm=='turning_point_one_shot')
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step)
PY_VALIDATE
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); m=x['metrics']
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local arm="$1" views="$2" checkpoint="$3" step="$4"
  local out="$RUN_ROOT/evals/$arm/random/airv$views"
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

for arm in "${ARMS[@]}"; do
  out="$RUN_ROOT/arms/$arm"
  mkdir -p "$out"
  if ! test -f "$out/CUDA_SMOKE_COMPLETE"; then
    smoke="$out/smoke"
    extra=()
    if test "$arm" = turning_point_one_shot; then
      extra+=(--turning-point-include-initial-aligned)
    fi
    if ! test -s "$smoke/step_1"; then
      test ! -e "$smoke/rl_run.json" || {
        echo "incomplete smoke exists: $smoke" >&2; exit 1;
      }
      env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --run-name "tp_grpo_${arm}_width2048_smoke" --steps 1 \
        --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
        --stepwise-advantage-coef 1 --stepwise-credit-mode "$arm" \
        "${extra[@]}" --optimizer adam_atan2 --learning-rate 1e-6 \
        --sft-coef 0.25 --position-coef 1 --entropy-coef 0.001 \
        --gradient-boundaries 4 \
        --gradient-boundary-selection stratified_uniform_all \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --disable-compile --wandb-mode disabled
    fi
    "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
r=json.loads(open(sys.argv[1]).readline())
for k in ('rl/stepwise_reward_delta','rl/stepwise_aggregated_reward',
          'rl/stepwise_turning_point','rl/stepwise_effective_reward',
          'rl/stepwise_latent_cosine_delta',
          'rl/stepwise_latent_reward_correlation'):
    assert k in r,k
assert r['step']==1
PY_SMOKE
    touch "$out/CUDA_SMOKE_COMPLETE"
  fi

  if ! validate_checkpoint "$arm" "$out/step_200" 200 2>/dev/null; then
    test ! -e "$out/rl_run.json" || {
      echo "incomplete TP-inspired arm exists: $out" >&2; exit 1;
    }
    extra=()
    if test "$arm" = turning_point_one_shot; then
      extra+=(--turning-point-include-initial-aligned)
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$out" \
        --run-name "drm_w2048_ttt5k_tp_${arm}_seed${RL_SEED}" \
        --steps 200 --prompt-batch-size 8 --group-size 4 \
        --augmentation-views 2 --augmentation-view-mode full \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --generalization-advantage-coef 1 --local-advantage-coef 1 \
        --stepwise-advantage-coef 1 --stepwise-credit-mode "$arm" \
        "${extra[@]}" --optimizer adam_atan2 --learning-rate 1e-6 \
        --sft-coef 0.25 --position-coef 1 --entropy-coef 0.001 \
        --token-temperature 0.9 --position-temperature 0.5 \
        --gradient-boundaries 4 \
        --gradient-boundary-selection stratified_uniform_all \
        --checkpoint-interval 50 --checkpoint-keep 4 --max-grad-norm 1 \
        --seed "$RL_SEED" --disable-compile \
        --wandb-project ARC-2026-DRM-RL
  fi

  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$out/step_$step" "$step"
    evaluate_one "$arm" 32 "$out/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RL" "$PRIOR_EGSPO" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior,egspo=map(Path,sys.argv[1:]); rows=[]
for arm in ('adjacent_one_shot','turning_point_one_shot'):
    for p in sorted((root/'evals'/arm/'random'/'airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'],-r['rl_step'])
winners={arm:max((r for r in rows if r['arm']==arm),key=key)
         for arm in ('adjacent_one_shot','turning_point_one_shot')}
control=json.loads((prior/'airv32_summary.json').read_text())['control']
egspo_winner=None
if (egspo/'winner.json').is_file(): egspo_winner=json.loads((egspo/'winner.json').read_text())
tp=winners['turning_point_one_shot']; adjacent=winners['adjacent_one_shot']
gate=tp['pass@2']>max(float(adjacent['pass@2']),float(control['pass@2']))
summary={'protocol':'TP-GRPO-inspired retained-boundary one-shot process credit',
 'fidelity':'four stratified retained boundaries; greedy one-shot completion, not ODE suffix',
 'selection':'pass@2,p1,p5,p10,cell; earliest step breaks ties',
 'rows':rows,'winners':winners,'scalar_control':control,
 'historical_egspo_winner_if_available':egspo_winner,'airv128_gate_passed':gate}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

GATE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["airv128_gate_passed"]))' "$RUN_ROOT/summary.json")"
if test "$GATE" -eq 1; then
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winners"]["turning_point_one_shot"]["rl_step"])' "$RUN_ROOT/summary.json")"
  evaluate_one turning_point_one_shot 128 \
    "$RUN_ROOT/arms/turning_point_one_shot/step_$WINNER_STEP" "$WINNER_STEP"
fi

touch "$RUN_ROOT/TP_GRPO_INSPIRED_RL_COMPLETE"
echo "[$(date -Is)] TP-GRPO-inspired retained-boundary screen complete"
