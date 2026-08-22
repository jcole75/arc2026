#!/usr/bin/env bash
set -euo pipefail

# Cached-behavior SLIM-RL pilot for DRM.  Three arms isolate rollout decoding:
# ordinary scheduled StepMerge, the strict paper tau-risk budget, and the
# released-code tau budget with a scheduled progress floor.  All arms use the
# same trace-free quadrature objective, optimizer-update count, source, and RNG.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_slim_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
DOPSD_RUN="${DRM_DOPSD_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_dopsd_rl_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_slim_rl_20260809}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval

RL_STEPS="${DRM_RL_STEPS:-50}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-8}"
MINIBATCH_SIZE="${DRM_SLIM_MINIBATCH_SIZE:-8}"
QUADRATURE_NODES="${DRM_SLIM_QUADRATURE_NODES:-3}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-820086}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(25 50)
ARMS=(scheduled tau_strict tau_floor)

if test "$RL_STEPS" -ne 50; then
  echo "The prespecified SLIM pilot requires DRM_RL_STEPS=50; got $RL_STEPS" >&2
  exit 1
fi
if test $((PROMPT_BATCH * GROUP_SIZE % MINIBATCH_SIZE)) -ne 0; then
  echo "SLIM rollout rows must divide evenly into minibatches" >&2
  exit 1
fi
EXPECTED_UPDATES_PER_ARM=$((RL_STEPS * PROMPT_BATCH * GROUP_SIZE / MINIBATCH_SIZE))
test "$EXPECTED_UPDATES_PER_ARM" -eq 200 || {
  echo "SLIM pilot must take exactly 200 optimizer updates per arm" >&2
  exit 1
}

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# dOPSD is deliberately the final optional predecessor. It now waits behind
# SD-RL, so either of its terminal markers proves the entire older queue has
# released the GH200.
while ! test -f "$DOPSD_RUN/DOPSD_RL_COMPLETE" \
  && ! test -f "$DOPSD_RUN/DOPSD_RL_SKIPPED"; do
  echo "[$(date -Is)] waiting for serialized dOPSD terminal marker"
  sleep 60
done

if ! test -f "$RUN_ROOT/SLIM_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_train_drm_rl.py tests/test_drm_rl.py \
    -k 'slim or tau_budget'
  "$PY" -m py_compile train_drm_rl.py models/drm_rl.py
  bash -n scripts/run_gh200_w2048_slim_rl.sh
  touch "$RUN_ROOT/SLIM_PREFLIGHT_COMPLETE"
fi

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$PRIOR_RUN/airv32_summary.json"; do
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
train_drm_rl_sha256=$(sha256sum train_drm_rl.py | awk '{print $1}')
drm_rl_sha256=$(sha256sum models/drm_rl.py | awk '{print $1}')
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out ARC-2 holdout30 evaluation only
arms=${ARMS[*]}
causal_difference=rollout remasking only
rl_steps_in_rollout_batches=$RL_STEPS
optimizer_updates_per_arm=$EXPECTED_UPDATES_PER_ARM
rl_optimizer=adamw
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=1
rl_rollout_rows=$((PROMPT_BATCH * GROUP_SIZE))
slim_minibatch_size=$MINIBATCH_SIZE
slim_quadrature_nodes=$QUADRATURE_NODES
slim_importance_sampling=length-normalized sequence
slim_advantage=unnormalized within-group centered exact reward
slim_clip_low=0.1
slim_clip_high=0.1
slim_kl_coefficient=0.01
slim_kl_estimator=exp(-delta)-1+delta
slim_behavior_cache=all rollout rows and quadrature states before any update
tau_threshold=0.9
tau_budget_multiplier=1.0
sft_coefficient=0
position_coefficient=0
entropy_coefficient=0
token_temperature=1.0
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
paper=https://arxiv.org/abs/2607.00208
released_code_commit=0c4960b612aeec5c536eef02b1a256c736d82208
EOF

arm_decoder() {
  case "$1" in
    scheduled) echo scheduled_drm_stepmerge ;;
    tau_strict) echo tau_budget_strict_paper_rule ;;
    tau_floor) echo tau_budget_with_scheduled_floor ;;
    *) return 1 ;;
  esac
}

train_arm() {
  local arm="$1" out="$RUN_ROOT/arms/$1"
  local remasking=scheduled
  local -a extra=()
  if test "$arm" != scheduled; then remasking=tau_budget; fi
  if test "$arm" = tau_floor; then extra+=(--tau-progress-floor); fi

  if test -s "$out/step_$RL_STEPS"; then return; fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete SLIM arm exists; refusing overwrite: $out" >&2
    exit 1
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "drm_w2048_ttt5k_slim_${arm}_g8_b4_mb8_s50_seed${RL_SEED}" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views 1 \
      --local-advantage-coef 1 --generalization-advantage-coef 0 \
      --token-objective slim_grpo --rollout-remasking "$remasking" \
      --tau-threshold 0.9 --tau-budget-multiplier 1.0 "${extra[@]}" \
      --slim-quadrature-nodes "$QUADRATURE_NODES" \
      --slim-minibatch-size "$MINIBATCH_SIZE" --slim-kl-coef 0.01 \
      --optimizer adamw --learning-rate "$RL_LR" --sft-coef 0 \
      --position-coef 0 --entropy-coef 0 --token-temperature 1.0 \
      --position-temperature 0.5 --gspo-clip-low 0.1 --gspo-clip-high 0.1 \
      --gradient-boundaries 1 --policy-epochs 1 \
      --checkpoint-interval 25 --checkpoint-keep 2 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
}

validate_checkpoint() {
  local arm="$1" step="$2"
  local path="$RUN_ROOT/arms/$arm/step_$step"
  local expected_decoder; expected_decoder="$(arm_decoder "$arm")"
  test -s "$path" || return 1
  "$PY" - "$path" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$RL_STEPS" "$expected_decoder" \
    "$MINIBATCH_SIZE" <<'PY_CHECKPOINT'
import json,sys,torch
checkpoint,metadata_path,source,step,total,decoder,minibatch=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='SLIM-RL cached-behavior minibatch quadrature policy optimization'
assert m['token_objective']=='slim_grpo'
assert m['slim_rollout_decoder']==decoder
assert m['slim_behavior_score_refresh']=='complete_rollout_batch_before_any_update'
assert m['slim_update_partitioning']=='sequential_rollout_row_minibatches'
assert m['slim_released_minibatch_fidelity'] is True
assert int(m['slim_minibatch_size'])==int(minibatch)
assert int(m['slim_quadrature_nodes'])==3
assert float(m['slim_kl_coef'])==0.01
assert float(m['sft_coef'])==0 and float(m['position_coef'])==0
assert float(m['entropy_coef'])==0 and int(m['augmentation_views'])==1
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
  local arm="$1" views="$2" step="$3"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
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

if ! test -f "$RUN_ROOT/SLIM_CUDA_SMOKE_COMPLETE"; then
  for arm in "${ARMS[@]}"; do
    smoke="$RUN_ROOT/smoke/$arm"; rm -rf "$smoke"; mkdir -p "$smoke"
    remasking=scheduled; extra=()
    if test "$arm" != scheduled; then remasking=tau_budget; fi
    if test "$arm" = tau_floor; then extra+=(--tau-progress-floor); fi
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --run-name "slim_${arm}_smoke" --steps 1 --prompt-batch-size 2 \
        --group-size 2 --augmentation-views 1 --token-objective slim_grpo \
        --rollout-remasking "$remasking" --tau-threshold 0.9 \
        --tau-budget-multiplier 1.0 "${extra[@]}" \
        --slim-quadrature-nodes 3 --slim-minibatch-size 2 --slim-kl-coef 0.01 \
        --optimizer adamw --learning-rate "$RL_LR" --sft-coef 0 \
        --position-coef 0 --entropy-coef 0 --token-temperature 1.0 \
        --gspo-clip-low 0.1 --gspo-clip-high 0.1 --gradient-boundaries 1 \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
        --seed "$RL_SEED" --disable-compile --wandb-mode disabled
    validate_smoke_decoder="$(arm_decoder "$arm")"
    "$PY" - "$smoke/rl_run.json" "$validate_smoke_decoder" <<'PY_SMOKE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['token_objective']=='slim_grpo'
assert x['slim_rollout_decoder']==sys.argv[2]
assert x['slim_released_minibatch_fidelity'] is True
PY_SMOKE
    test -s "$smoke/step_1"; rm -f "$smoke/step_1"
  done
  touch "$RUN_ROOT/SLIM_CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  train_arm "$arm"
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$step"
    evaluate_one "$arm" 32 "$step"
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); prior=Path(sys.argv[2]); rows=[]
for p in sorted((root/'evals').glob('*/random/airv32/step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; arm=p.parents[3].name
    step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
      'optimizer_updates':step*4,
      **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
      'cell_accuracy':m['all']['accuracy'],
      'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
baseline=json.loads((prior/'airv32_summary.json').read_text())
summary={'protocol':'cached-behavior SLIM-RL rollout-decoder ablation',
 'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
 'rows':rows,'winner':winner,'baseline_control':baseline['control']}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

WIN_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/winner.json")"
WIN_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
evaluate_one "$WIN_ARM" 128 "$WIN_STEP"

for views in 32 128; do
  control="$PRIOR_RUN/evals/random_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json"
  treatment="$RUN_ROOT/evals/$WIN_ARM/random/airv$views/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json"
  "$PY" scripts/compare_arc_candidate_ranks.py --control "$control" \
    --treatment "$treatment" --output "$RUN_ROOT/control_vs_winner_airv$views.json"
done

touch "$RUN_ROOT/SLIM_RL_COMPLETE"
echo "[$(date -Is)] cached-behavior SLIM pilot complete winner=$WIN_ARM step=$WIN_STEP"
