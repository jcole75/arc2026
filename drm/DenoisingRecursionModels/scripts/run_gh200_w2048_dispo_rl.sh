#!/usr/bin/env bash
set -euo pipefail

# DiSPO-style fixed-state branch-credit pilot. It is serialized after the
# row/tree studies so it cannot compete with conjoint pretraining or full eval.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_dispo_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
ROW_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809"
TREE_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_tree_tmpo_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_dispo_rl_20260809}"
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
CHECKPOINT_INTERVAL=25
MILESTONES=(25 50 75 100 125 150 175 200)

if test "$RL_STEPS" -ne 200; then
  echo "This prespecified pilot requires DRM_RL_STEPS=200; got $RL_STEPS" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$TREE_RUN/TREE_TMPO_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for shared-prefix tree RL pilot"
  sleep 60
done

if ! test -f "$RUN_ROOT/DISPO_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'fixed_state'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_dispo_rl.sh
  touch "$RUN_ROOT/DISPO_PREFLIGHT_COMPLETE"
fi

# Reuse the row pilot's audited coverage-first source. This selection reads
# holdout query labels and is therefore a diagnostic, not deployable policy
# selection. Training itself still uses support-derived rows only.
test -s "$ROW_RUN/source_selection.json"
eval "$("$PY" - "$ROW_RUN/source_selection.json" <<'PY_SOURCE'
import json,shlex,sys
x=json.load(open(sys.argv[1])); assert x['selection_uses_query_labels'] is True
assert x['deployable_selection'] is False
w=x['winner']; checkpoint=w['checkpoint']
print('SOURCE_CHECKPOINT='+shlex.quote(checkpoint))
print('SOURCE_CONFIG='+shlex.quote(str(__import__('pathlib').Path(checkpoint).parent/'all_config.yaml')))
print('SOURCE_STEP='+shlex.quote(str(w['step'])))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as f:
  for chunk in iter(lambda:f.read(16<<20),b''): h.update(chunk)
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
protocol=terminal generalized GRPO plus DiSPO-style fixed-state branch credit
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_ttt_step=$SOURCE_STEP
source_selection=$ROW_RUN/source_selection.json
source_selection_uses_query_labels=true
source_selection_deployable=false
training_split=support-derived train only
query_split=held-out evaluation only
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
fixed_state_step_coef=0.1
fixed_state_branches=2
fixed_state_late_power=4.0
rl_seed=$RL_SEED
selection=AIRV32 pass@max then pass@2 pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then
  echo "[$(date -Is)] DiSPO preflight complete"
  exit 0
fi

validate_checkpoint() {
  local checkpoint="$1" step="$2" total="$3"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$total" <<'PY_CHECKPOINT'
import json,sys,torch
checkpoint,metadata_path,source,step,total=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='DiSPO-style fixed-state branch credit with terminal REINFORCE'
assert float(m['fixed_state_step_coef'])==0.1
assert int(m['fixed_state_branches'])==2
assert float(m['fixed_state_late_power'])==4.0
assert int(m['policy_epochs'])==1 and m['token_objective']=='reinforce'
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==int(total)
assert 'model_state_dict' in x
PY_CHECKPOINT
}

train_dispo() {
  local out="$RUN_ROOT/arm"
  if validate_checkpoint "$out/step_$RL_STEPS" "$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete DiSPO arm"
    return
  fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete DiSPO arm exists at $out; refusing to overwrite" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_fixed_state_alpha01_z2" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode full --local-advantage-coef 1.0 \
      --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --fixed-state-step-coef 0.1 --fixed-state-branches 2 \
      --fixed-state-late-power 4.0 --optimizer adam_atan2 \
      --learning-rate "$RL_LR" --sft-coef 0.25 --position-coef 1.0 \
      --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval "$CHECKPOINT_INTERVAL" --checkpoint-keep 8 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$out/step_$step" "$step" "$RL_STEPS"
  done
}

# Exercise the real width-2048 policy once before committing to 200 updates.
if ! test -f "$RUN_ROOT/DISPO_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke"
  if ! test -s "$smoke/step_1"; then
    test ! -e "$smoke/rl_run.json" || {
      echo "incomplete DiSPO smoke exists at $smoke" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --run-name "$(basename "$RUN_ROOT")_smoke" \
        --steps 1 --prompt-batch-size 1 --group-size 2 \
        --augmentation-views 1 --fixed-state-step-coef 0.1 \
        --fixed-state-branches 2 --fixed-state-late-power 4.0 \
        --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
        --position-coef 1.0 --entropy-coef 1e-3 --token-temperature 0.9 \
        --position-temperature 0.5 --gradient-boundaries 4 \
        --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1.0 \
        --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/rl_run.json" "$smoke/step_1" <<'PY_SMOKE'
import json,sys,torch
m=json.load(open(sys.argv[1])); assert float(m['fixed_state_step_coef'])==0.1
x=torch.load(sys.argv[2],map_location='cpu',weights_only=False)
assert int(x['step'])==1 and int(x['total_steps'])==1
PY_SMOKE
  touch "$RUN_ROOT/DISPO_CUDA_SMOKE_COMPLETE"
fi

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); g='ARC/arc2_holdout30'
for k in (1,2,5,10,views): assert math.isfinite(float(x['metrics'][f'{g}/pass@{k}']))
assert math.isfinite(float(x['metrics']['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3" views="$4"
  local out="$RUN_ROOT/evals/random_${label}/airv${views}"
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

evaluate_one control "$SOURCE_CHECKPOINT" "$SOURCE_STEP" 32
train_dispo
for step in "${MILESTONES[@]}"; do
  evaluate_one dispo "$RUN_ROOT/arm/step_$step" "$step" 32
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$ROW_RUN" "$TREE_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,prior,row,tree=map(Path,sys.argv[1:]); rows=[]; group='ARC/arc2_holdout30'
for arm in ('control','dispo'):
  for path in sorted((root/f'evals/random_{arm}/airv32').glob('step_*/metrics.json')):
    x=json.loads(path.read_text()); m=x['metrics']; step=int(path.parent.name[5:])
    rows.append({'arm':arm,'rl_step':0 if arm=='control' else step,'checkpoint':x['checkpoint'],
      **{f'pass@{k}':float(m[f'{group}/pass@{k}']) for k in (1,2,5,10,32)},
      'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':m['all'].get('shape_accuracy')})
def key(r): return tuple(r[f'pass@{k}'] for k in (32,2,1,5,10))+(r['cell_accuracy'],)
winner=max((r for r in rows if r['arm']=='dispo'),key=key)
summary={'protocol':'terminal generalized GRPO plus fixed-state Z2 action-only credit alpha 0.1',
 'selection':'pass@max,p2,p1,p5,p10,cell','rows':rows,'winner':winner,
 'historical_scalar_winner':json.loads((prior/'winner.json').read_text()),
 'row_pilot':json.loads((row/'airv32_summary.json').read_text()),
 'tree_pilot':json.loads((tree/'airv32_summary.json').read_text())}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

eval "$("$PY" - "$RUN_ROOT/winner.json" <<'PY_WINNER'
import json,shlex,sys
r=json.load(open(sys.argv[1]))
print('WIN_STEP='+shlex.quote(str(r['rl_step'])))
print('WIN_CHECKPOINT='+shlex.quote(r['checkpoint']))
PY_WINNER
)"
evaluate_one control "$SOURCE_CHECKPOINT" "$SOURCE_STEP" 128
evaluate_one dispo "$WIN_CHECKPOINT" "$WIN_STEP" 128
for views in 32 128; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$RUN_ROOT/evals/random_control/airv$views/step_$SOURCE_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/random_dispo/airv$views/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/control_vs_dispo_airv${views}.json"
done

touch "$RUN_ROOT/DISPO_RL_COMPLETE"
echo "[$(date -Is)] DiSPO fixed-state RL pilot complete"
