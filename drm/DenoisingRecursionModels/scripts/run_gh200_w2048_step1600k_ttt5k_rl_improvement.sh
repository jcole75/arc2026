#!/usr/bin/env bash
set -euo pipefail

# Improve the strongest in-trajectory TTT-5k checkpoint from the step-1.6M
# width-2048 model.  Screen a two-view generalized mask-aware RL trajectory
# against a matched view-local-only mechanism control, then promote the best
# exact pass@2 milestone to AIRV-128.  Training is support-only; the fixed
# holdout query outputs are used by evaluate_checkpoint.py only.

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${PYTHON_BIN:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
UPSTREAM="${DRM_UPSTREAM_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml}"
TRAIN_DATA="${DRM_TRAIN_DATA:-/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_aug0_seed626262}"
SUITES_BASE="${DRM_SUITES_BASE:-$UPSTREAM/suites}"
RUN_ROOT="${DRM_RUN_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808}"
CONFIG="${DRM_EVAL_CONFIG:-cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
RL_SEED="${DRM_RL_SEED:-820081}"
RL_STEPS="${DRM_RL_STEPS:-200}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-8}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
AUGMENTATION_VIEWS="${DRM_RL_AUGMENTATION_VIEWS:-2}"
RL_LR="${DRM_RL_LR:-1e-6}"
CHECKPOINT_INTERVAL="${DRM_RL_CHECKPOINT_INTERVAL:-25}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(25 50 75 100 125 150 175 200)

cd "$ROOT"
test -x "$PY"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES_BASE/aug32/eval_suite_manifest.json"
test -s "$SUITES_BASE/aug128/eval_suite_manifest.json"
mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms" "$RUN_ROOT/evals"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib, sys
h=hashlib.sha256()
with open(sys.argv[1], 'rb') as f:
    for chunk in iter(lambda: f.read(16 << 20), b''):
        h.update(chunk)
print(h.hexdigest())
PY_SHA
)"

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
pretrain_sha256=$(sha256sum "$ROOT/pretrain.py" | awk '{print $1}')
rm_sha256=$(sha256sum "$ROOT/models/recursive_reasoning/rm.py" | awk '{print $1}')
protocol=TTT5k in-trajectory parent -> generalized mask-aware RL trajectory and matched local-only control -> fixed AIRV32 selection -> AIRV128 confirmation
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
source_ttt_lineage=selected_ttt10000 in-trajectory EMA snapshot
training_split=support-derived train only
query_split=held-out test evaluation only
training_data=$TRAIN_DATA
online_augmentation=coupled per-update D4 plus color permutation plus translation
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2 inherited from TTT source config
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
rl_sft_coefficient=0.25
rl_entropy_coefficient=0.001
rl_position_coefficient=1.0
rl_gradient_boundaries=4
rl_seed=$RL_SEED
checkpoint_interval=$CHECKPOINT_INTERVAL
milestones=${MILESTONES[*]}
selection_metric=exact pass@2 then pass@1 pass@5 pass@10 cell accuracy
primary_remasking=random matched to 17.22-percent control
mechanism_remasking=confidence
eval_seed=$EVAL_SEED
eval_batch=$EVAL_BATCH
EOF

validate_rl_checkpoint() {
  local arm="$1" step="$2"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" || return 1
  test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" "$SOURCE_CHECKPOINT" "$TRAIN_DATA" "$step" "$RL_STEPS" "$RL_LR" <<'PY_VALIDATE_RL'
import json, sys, torch
checkpoint, metadata_path, source, data_path, expected_step, total_steps, learning_rate = sys.argv[1:]
metadata=json.load(open(metadata_path))
assert metadata['load_checkpoint'] == source
assert metadata['data_path'] == data_path
assert int(metadata['steps']) == int(total_steps)
assert float(metadata['learning_rate']) == float(learning_rate)
payload=torch.load(checkpoint, map_location='cpu', weights_only=False)
assert int(payload['step']) == int(expected_step)
assert int(payload['total_steps']) == int(total_steps)
assert 'model_state_dict' in payload
PY_VALIDATE_RL
}

train_arm() {
  local arm="$1" local_coef="$2" generalized_coef="$3"
  local out="$RUN_ROOT/arms/$arm"
  if validate_rl_checkpoint "$arm" "$RL_STEPS" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete RL arm=$arm"
    return
  fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete RL arm exists at $out; refusing to overwrite it" >&2
    exit 1
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] training arm=$arm local_coef=$local_coef generalized_coef=$generalized_coef logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" \
      --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEPS" \
      --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" \
      --augmentation-views "$AUGMENTATION_VIEWS" \
      --local-advantage-coef "$local_coef" \
      --generalization-advantage-coef "$generalized_coef" \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --learning-rate "$RL_LR" \
      --sft-coef 0.25 \
      --position-coef 1.0 \
      --entropy-coef 0.001 \
      --token-temperature 0.9 \
      --position-temperature 0.5 \
      --gradient-boundaries 4 \
      --checkpoint-interval "$CHECKPOINT_INTERVAL" \
      --checkpoint-keep 10 \
      --max-grad-norm 1.0 \
      --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online \
      --disable-compile
  for step in "${MILESTONES[@]}"; do
    validate_rl_checkpoint "$arm" "$step"
  done
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" <<'PY_VALIDATE_METRICS'
import json, math, sys
p=json.load(open(sys.argv[1])); assert p['checkpoint'] == sys.argv[2]
assert int(p['step']) == int(sys.argv[3]); m=p['metrics']
for k in (1,2,5,10):
    assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_VALIDATE_METRICS
}

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3" views="$4" remasking="$5"
  local confidence=false
  test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/${remasking}_${label}/airv${views}"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step"; then
    echo "[$(date -Is)] reusing eval label=$label step=$step AIRV-$views remasking=$remasking"
    return
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] evaluating label=$label step=$step AIRV-$views remasking=$remasking"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$CONFIG" \
      --checkpoint "$checkpoint" \
      --output-dir "$out" \
      --step "$step" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES_BASE/aug${views}]" \
      "data_paths_test=[$SUITES_BASE/aug${views}]" \
      eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      evaluators.0.pass_Ks="[1,2,5,10,${views}]"
  metrics_valid "$metrics" "$checkpoint" "$step"
}

# This is intentionally the same source checkpoint and fixed suite as the
# existing 17.22% pass@2 result; evaluation is retained under this run as an
# explicit matched control rather than inferred from a different lineage.
evaluate_one control "$SOURCE_CHECKPOINT" 5000 32 random

train_arm combined 1.0 1.0
for step in "${MILESTONES[@]}"; do
  evaluate_one combined "$RUN_ROOT/arms/combined/step_$step" "$step" 32 random
done

train_arm local_only 1.0 0.0
for step in "${MILESTONES[@]}"; do
  evaluate_one local_only "$RUN_ROOT/arms/local_only/step_$step" "$step" 32 random
done

"$PY" - "$RUN_ROOT" <<'PY_SELECT'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
control_path=root/'evals/random_control/airv32/step_5000/metrics.json'
control=json.loads(control_path.read_text())['metrics']
rows.append({
    'arm':'control','rl_step':0,'checkpoint':json.loads(control_path.read_text())['checkpoint'],
    **{f'pass@{k}':control[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10)},
    'pass@32':control['ARC/arc2_holdout30/pass@32'],
    'cell_accuracy':control['all']['accuracy'],
    'shape_accuracy':control['all'].get('shape_accuracy'),
})
for arm in ('combined','local_only'):
    for p in sorted((root/f'evals/random_{arm}/airv32').glob('step_*/metrics.json')):
        payload=json.loads(p.read_text()); m=payload['metrics']; step=int(p.parent.name.removeprefix('step_'))
        rows.append({
            'arm':arm,'rl_step':step,'checkpoint':payload['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],
            'shape_accuracy':m['all'].get('shape_accuracy'),
        })
treatments=[r for r in rows if r['arm'] != 'control']
winner=max(treatments,key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy']))
summary={'selection_protocol':'AIRV32 random remasking; pass@2, pass@1, pass@5, pass@10, cell accuracy',
         'control':rows[0],'rows':rows,'winner':winner,
         'winner_pass2_delta':winner['pass@2']-rows[0]['pass@2']}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

eval "$("$PY" - "$RUN_ROOT/winner.json" <<'PY_WINNER'
import json, shlex, sys
w=json.load(open(sys.argv[1]))
print('WINNER_ARM='+shlex.quote(w['arm']))
print('WINNER_STEP='+shlex.quote(str(w['rl_step'])))
print('WINNER_CHECKPOINT='+shlex.quote(w['checkpoint']))
PY_WINNER
)"

evaluate_one control "$SOURCE_CHECKPOINT" 5000 128 random
evaluate_one "$WINNER_ARM" "$WINNER_CHECKPOINT" "$WINNER_STEP" 128 random
evaluate_one control "$SOURCE_CHECKPOINT" 5000 32 confidence
evaluate_one "$WINNER_ARM" "$WINNER_CHECKPOINT" "$WINNER_STEP" 32 confidence
evaluate_one control "$SOURCE_CHECKPOINT" 5000 128 confidence
evaluate_one "$WINNER_ARM" "$WINNER_CHECKPOINT" "$WINNER_STEP" 128 confidence

"$PY" - "$RUN_ROOT" "$WINNER_ARM" "$WINNER_STEP" <<'PY_FINAL'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); arm=sys.argv[2]; step=int(sys.argv[3]); rows=[]
for remasking in ('random','confidence'):
    for views in (32,128):
        for label, metric_step in (('control',5000),(arm,step)):
            p=root/f'evals/{remasking}_{label}/airv{views}/step_{metric_step}/metrics.json'
            x=json.loads(p.read_text()); m=x['metrics']
            rows.append({
                'remasking':remasking,'airv_views':views,'arm':label,
                'rl_step':0 if label == 'control' else step,
                **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10)},
                f'pass@{views}':m[f'ARC/arc2_holdout30/pass@{views}'],
                'cell_accuracy':m['all']['accuracy'],
                'shape_accuracy':m['all'].get('shape_accuracy'),
            })
(root/'final_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY_FINAL

touch "$RUN_ROOT/RL_IMPROVEMENT_COMPLETE"
echo "[$(date -Is)] RL improvement experiment complete: $RUN_ROOT/final_summary.json"
