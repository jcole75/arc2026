#!/usr/bin/env bash
set -euo pipefail

# Fresh-rollout, phasewise categorical adaptation of Discrete Tilt Matching
# (arXiv:2604.18739). The fixed teacher is updated only by EMA promotion at a
# phase boundary. This omits the paper's replay buffer and is not CTMC-exact.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_dtm_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_temporal_consistency_ttt_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_dtm_rl_20260809}"
REFERENCE_UPDATE="${DRM_DTM_REFERENCE_UPDATE:-phase_boundary_ema_promotion}"
COMPLETE_MARKER="${DRM_DTM_COMPLETE_MARKER:-DTM_RL_COMPLETE}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS=200
PHASE_STEPS=100
EMA_DECAY=0.95
PROMPT_BATCH=8
GROUP_SIZE=4
AUGMENTATION_VIEWS=2
RL_LR=1e-5
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(100 200)
read -r -a ARMS <<< "${DRM_DTM_ARMS:-h0 h05 h1}"

declare -A TILT_INCREMENT=(
  [h0]=0
  [h05]=0.5
  [h1]=1
)

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/TEMPORAL_CONSISTENCY_TTT_COMPLETE"; do
  echo "[$(date -Is)] waiting for temporal-consistency predecessor"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$PRIOR_RUN/winner.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/DTM_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'dtm or discrete_tilt'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_dtm_rl.sh
  touch "$RUN_ROOT/DTM_PREFLIGHT_COMPLETE"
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
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
protocol=fresh-rollout phasewise categorical Discrete Tilt Matching
paper=https://arxiv.org/abs/2604.18739
official_code=https://github.com/yuyuanchen0/dtm
adaptation_warning=absorbing categorical forward states; deployed DRM is nonmonotone; no replay buffer
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
arms=${ARMS[*]}
dtm_tilt_increment=0 0.5 1
dtm_phase_steps=$PHASE_STEPS
dtm_reference_update=$REFERENCE_UPDATE
dtm_phase_count=$([[ "$REFERENCE_UPDATE" == phase_boundary_ema_promotion ]] && echo $((RL_STEPS / PHASE_STEPS)) || echo 1)
dtm_cumulative_tilt=$([[ "$REFERENCE_UPDATE" == phase_boundary_ema_promotion ]] && echo "0 1 2" || echo "fixed per-run target")
dtm_ema_decay=$EMA_DECAY
dtm_control_variate=1
dtm_uniform_mask_samples=3
dtm_rollouts=fresh from fixed phase teacher every update
dtm_teacher_update=$REFERENCE_UPDATE
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
sft_coefficient=0.25 matched support anchor
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell across arm and phase boundary
confirmation=random and confidence AIRV32/128 for selected checkpoint
eval_seed=$EVAL_SEED
EOF

validate_checkpoint() {
  local arm="$1" checkpoint="$2" step="$3"
  local increment="${TILT_INCREMENT[$arm]}"
  test -s "$checkpoint" && test -s "$RUN_ROOT/$arm/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/$arm/rl_run.json" "$SOURCE_CHECKPOINT" \
    "$step" "$RL_STEPS" "$increment" "$PHASE_STEPS" "$EMA_DECAY" \
    "$REFERENCE_UPDATE" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,increment,phase_steps,decay,reference_update=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='variance-controlled categorical Discrete Tilt Matching adaptation'
assert m['token_objective']=='dtm' and int(m['policy_epochs'])==1
assert float(m['dtm_tilt_increment'])==float(increment)
assert int(m['dtm_phase_steps'])==int(phase_steps)
expected_phases=int(total)//int(phase_steps) if reference_update=='phase_boundary_ema_promotion' else 1
assert int(m['dtm_phase_count'])==expected_phases
assert float(m['dtm_ema_decay'])==float(decay)
assert int(m['dtm_mask_samples'])==3
expected_reference='fixed_phase_teacher' if reference_update=='phase_boundary_ema_promotion' else 'frozen_exact_source_model'
assert m['dtm_reference']==expected_reference
assert m['dtm_reference_update']==reference_update
assert m['dtm_rollout_buffer']=='fresh_teacher_rollouts_each_update'
assert float(m['position_coef'])==0 and float(m['entropy_coef'])==0
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==int(total)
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
  local arm="$1" remasking="$2" views="$3" checkpoint="$4" step="$5"
  local confidence=false; test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/$arm/$remasking/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if ! test -f "$RUN_ROOT/DTM_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke_h05"
  if test -e "$smoke/rl_run.json" && ! test -s "$smoke/step_1"; then
    echo "incomplete DTM smoke exists; refusing overwrite: $smoke" >&2
    exit 1
  fi
  if ! test -s "$smoke/step_1"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name dtm_phasewise_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --token-objective dtm --dtm-tilt-increment 0.5 --dtm-phase-steps 1 \
      --dtm-ema-decay "$EMA_DECAY" --dtm-mask-samples 3 \
      --dtm-reference-update "$REFERENCE_UPDATE" \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --gradient-boundaries 1 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" "$REFERENCE_UPDATE" <<'PY_SMOKE'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==1 and rows[0]['step']==1
for key in ('dtm_loss','dtm_forward_kl','dtm_reverse_kl','dtm_reward_tilt_term','dtm_active_fraction'):
    assert key in rows[0]
expected_promotion=1 if sys.argv[2]=='phase_boundary_ema_promotion' else 0
assert rows[0]['train/dtm_phase_promoted']==expected_promotion
PY_SMOKE
  touch "$RUN_ROOT/DTM_CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  mkdir -p "$RUN_ROOT/$arm"
  if ! validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
    if test -e "$RUN_ROOT/$arm/rl_run.json"; then
      echo "incomplete DTM arm exists; refusing overwrite: $arm" >&2
      exit 1
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/$arm" \
        --run-name "drm_w2048_ttt5k_dtm_${arm}_g4_v2_b8_s200_seed820081" \
        --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
        --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
        --augmentation-view-mode full --token-objective dtm \
        --dtm-tilt-increment "${TILT_INCREMENT[$arm]}" \
        --dtm-phase-steps "$PHASE_STEPS" --dtm-ema-decay "$EMA_DECAY" \
        --dtm-reference-update "$REFERENCE_UPDATE" \
        --dtm-mask-samples 3 --optimizer adam_atan2 --learning-rate "$RL_LR" \
        --sft-coef 0.25 --position-coef 0 --entropy-coef 0 \
        --gradient-boundaries 1 --checkpoint-interval "$PHASE_STEPS" \
        --checkpoint-keep 2 --max-grad-norm 1.0 --seed "$RL_SEED" \
        --disable-compile --wandb-project ARC-2026-DRM-RL
  fi
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$step" "$step"
    evaluate_one "$arm" random 32 "$RUN_ROOT/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "${ARMS[*]}" "$REFERENCE_UPDATE" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior=map(Path,sys.argv[1:3]); arms=sys.argv[3].split(); reference_update=sys.argv[4]; rows=[]
for arm in arms:
    for p in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
summary={'protocol':'fresh-rollout categorical Discrete Tilt Matching adaptation',
 'reference_update':reference_update,
 'adaptation_warning':'no replay buffer; deployed DRM is not an absorbing monotone CTMC',
 'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell across arm and phase boundary',
 'rows':rows,'winner':winner,
 'baselines':{'generalized_reinforce':json.loads((prior/'winner.json').read_text())}}
(root/'random_airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

WINNER_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/winner.json")"
WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/$WINNER_ARM/step_$WINNER_STEP"
evaluate_one "$WINNER_ARM" random 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one "$WINNER_ARM" confidence 32 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one "$WINNER_ARM" confidence 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"

touch "$RUN_ROOT/$COMPLETE_MARKER"
echo "[$(date -Is)] categorical DTM-style run complete reference_update=$REFERENCE_UPDATE winner=$WINNER_ARM step=$WINNER_STEP"
