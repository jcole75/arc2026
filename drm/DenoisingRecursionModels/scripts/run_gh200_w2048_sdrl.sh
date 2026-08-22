#!/usr/bin/env bash
set -euo pipefail

# Controlled DiffusionGemma-inspired sampler-distillation + RL adaptation.
# This is not a reproduction of the undisclosed SD-RL objective: it combines
# DRM's audited exact-reward REINFORCE loss with verified dOPSD future-state
# distillation on a 32-boundary online trajectory, with both component arms.

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_sdrl_20260809}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
WAIT_ROOT="${DRM_WAIT_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_grow_rl_20260809}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_sdrl_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
ARMS=(reward_only32 distill_only32 joint_sdrl32)
MILESTONES=(25 50 100)
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN/arms" "$RUN/evals" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another SD-RL launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$WAIT_ROOT/GROW_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for categorical GROW screen"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! test -f "$RUN/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_train_drm_rl_views.py -k 'dopsd or sdrl or rollout_horizon'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  "$PY" scripts/audit_sdrl_protocol.py \
    --source-config "$SOURCE_CONFIG" \
    --source-checkpoint "$SOURCE_CHECKPOINT" \
    --data-root "$TRAIN_DATA" --trainer-source train_drm_rl.py \
    --model-source models/drm_rl.py \
    --launcher scripts/run_gh200_w2048_sdrl.sh \
    --output "$RUN/protocol.json"
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

train_arm() {
  local arm="$1" objective=reinforce
  test "$arm" = distill_only32 && objective=dopsd
  test "$arm" = joint_sdrl32 && objective=sdrl
  local out="$RUN/arms/$arm"
  if test -s "$out/step_100"; then return; fi
  mkdir -p "$out"
  local dopsd_args=()
  if test "$objective" != reinforce; then
    dopsd_args+=(--dopsd-coef 1.0 --dopsd-mask-threshold 0.5 --dopsd-jsd-beta 0.5)
  fi
  env DISABLE_COMPILE=1 WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "drm_w2048_${arm}_g4_v2_b8_s100_seed820081" \
      --steps 100 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --token-objective "$objective" --rollout-inference-steps 32 \
      "${dopsd_args[@]}" \
      --optimizer adam_atan2 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 1 \
      --checkpoint-interval 25 --checkpoint-keep 4 --max-grad-norm 1.0 \
      --seed 820081 --disable-compile --wandb-project ARC-2026-DRM-RL
  test -s "$out/step_100"
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" nfe="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$nfe" <<'PY_VALIDATE'
import json, math, sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3])
assert int(x['benchmark']['diffusion_num_inference_steps'])==int(sys.argv[4])
m=x['metrics']; group='ARC/arc2_holdout30'
for k in (1,2,5,10,32): assert math.isfinite(float(m[f'{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_VALIDATE
}

evaluate_one() {
  local arm="$1" checkpoint="$2" step="$3" nfe="$4"
  local out="$RUN/evals/$arm/nfe$nfe"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$nfe"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug32]" \
      "data_paths_test=[$SUITES/aug32]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps="$nfe" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$nfe"
}

for arm in "${ARMS[@]}"; do
  train_arm "$arm"
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$arm" "$RUN/arms/$arm/step_$step" "$step" 8
  done
done

for nfe in 8 16 32; do
  evaluate_one source "$SOURCE_CHECKPOINT" 5000 "$nfe"
done

"$PY" - "$RUN" <<'PY_SELECT'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); arms=('reward_only32','distill_only32','joint_sdrl32')
def row(arm, step, nfe):
    p=root/'evals'/arm/f'nfe{nfe}'/f'step_{step}'/'metrics.json'
    x=json.loads(p.read_text()); m=x['metrics']; g='ARC/arc2_holdout30'
    return {'arm':arm,'step':step,'nfe':nfe,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':float(m[f'{g}/pass@{k}']) for k in (1,2,5,10,32)},
            'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(p)}
def key(x): return tuple(x[k] for k in ('pass@2','pass@1','pass@5','pass@10','cell_accuracy'))
screen=[row(a,s,8) for a in arms for s in (25,50,100)]
winners={a:max((x for x in screen if x['arm']==a),key=key) for a in arms}
(root/'nfe8_screen.json').write_text(json.dumps({'rows':screen,'winners':winners},indent=2)+'\n')
print(json.dumps(winners,indent=2))
PY_SELECT

for arm in "${ARMS[@]}"; do
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winners"][sys.argv[2]]["step"])' "$RUN/nfe8_screen.json" "$arm")"
  for nfe in 16 32; do
    evaluate_one "$arm" "$RUN/arms/$arm/step_$WINNER_STEP" "$WINNER_STEP" "$nfe"
  done
done

"$PY" - "$RUN" <<'PY_SUMMARY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); screen=json.loads((root/'nfe8_screen.json').read_text())
rows=[]
for arm in ('source','reward_only32','distill_only32','joint_sdrl32'):
    step=5000 if arm=='source' else int(screen['winners'][arm]['step'])
    for nfe in (8,16,32):
        p=root/'evals'/arm/f'nfe{nfe}'/f'step_{step}'/'metrics.json'
        x=json.loads(p.read_text()); m=x['metrics']; g='ARC/arc2_holdout30'
        rows.append({'arm':arm,'step':step,'nfe':nfe,'checkpoint':x['checkpoint'],
                     **{f'pass@{k}':float(m[f'{g}/pass@{k}']) for k in (1,2,5,10,32)},
                     'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(p)})
summary={
 'protocol':'explicit DRM adaptation of joint sampler distillation and RL; not paper-faithful',
 'teacher_horizon':32,
 'student_evaluation_horizons':[8,16,32],
 'arms':['frozen source','exact-reward REINFORCE only','verified future-state distillation only','joint reward plus distillation'],
 'selection':'within-arm checkpoint at NFE8 by pass@2, pass@1, pass@5, pass@10, cell accuracy',
 'compute_matching':'online rollout, prompts, and optimizer updates match; joint has one extra replay forward per update',
 'protocol_path':str(root/'protocol.json'),
 'rows':rows,
}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN/SDRL_COMPLETE"
echo "[$(date -Is)] controlled SD-RL screen complete"
