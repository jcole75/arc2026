#!/usr/bin/env bash
set -euo pipefail

# Exact-verifier fixed-baseline Sign GRPO, motivated by the binary-reward
# gradient-starvation analysis in arXiv:2605.07689. This is serialized behind
# the latent UPM scheduler screen. The scalar control, 50/50 hybrid, and pure
# Sign arm share every rollout/training setting and seed.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_binary_sign_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_latent_upm_scheduler_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_binary_sign_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS=200
PROMPT_BATCH=8
GROUP_SIZE=4
AUGMENTATION_VIEWS=2
RL_LR=1e-6
RL_SEED=826089
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(100 200)
ARMS=(scalar hybrid sign)
declare -A SIGN_COEF=([scalar]=0 [hybrid]=0.5 [sign]=1)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/LATENT_UPM_SCHEDULER_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for latent UPM scheduler predecessor"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'binary_sign or pass_at'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_binary_sign_rl.sh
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
paper=https://arxiv.org/abs/2605.07689
protocol=matched fixed-baseline binary exact-verifier Sign advantage screen
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
arms=${ARMS[*]}
binary_sign_exact_coefficients=0 0.5 1
advantage_definition=A=2*exact_grid_reward-1
group_size=$GROUP_SIZE
prompt_batch=$PROMPT_BATCH
augmentation_views=$AUGMENTATION_VIEWS
rollout_rows_per_update=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
online_augmentation=coupled per-update D4 plus color permutation plus translation
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
sft_coefficient=0.25
position_coefficient=1.0
entropy_coefficient=0.001
gradient_boundaries=4
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
conditional_confirmation=winner non-scalar and pass@2 strictly exceeds matched scalar; AIRV128
eval_seed=$EVAL_SEED
EOF

validate_checkpoint() {
  local run_dir="$1" checkpoint="$2" step="$3" coef="$4"
  test -s "$checkpoint" && test -s "$run_dir/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$run_dir/rl_run.json" "$SOURCE_CHECKPOINT" \
    "$step" "$coef" "$GROUP_SIZE" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,coef,group_size=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['token_objective']=='reinforce' and int(m['policy_epochs'])==1
assert float(m['binary_sign_exact_coef'])==float(coef)
assert float(m['pass_at_k_exact_coef'])==0
assert m['binary_sign_estimator']=='fixed_reward_baseline_0.5_wrong_minus1_correct_plus1'
assert int(m['group_size'])==int(group_size)
assert float(m['position_coef'])==1 and float(m['entropy_coef'])==0.001
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==200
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
  local label="$1" views="$2" checkpoint="$3" step="$4"
  local out="$RUN_ROOT/evals/$label/random/airv$views"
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

train_arm() {
  local arm="$1" coef="$2"
  local run_dir="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$run_dir" "$run_dir/step_$RL_STEPS" \
      "$RL_STEPS" "$coef" 2>/dev/null; then return; fi
  if test -e "$run_dir/rl_run.json"; then
    echo "incomplete binary Sign arm exists; refusing overwrite: $run_dir" >&2
    exit 1
  fi
  mkdir -p "$run_dir"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$run_dir" \
      --run-name "drm_w2048_ttt5k_binary_sign_${arm}_seed${RL_SEED}" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode full --token-objective reinforce \
      --binary-sign-exact-coef "$coef" \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --local-advantage-coef 1 --generalization-advantage-coef 1 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval 100 --checkpoint-keep 2 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
}

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke_sign"
  if ! test -s "$smoke/step_1"; then
    test ! -e "$smoke/rl_run.json" || { echo "incomplete smoke exists" >&2; exit 1; }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name binary_sign_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --token-objective reinforce --binary-sign-exact-coef 1 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --gradient-boundaries 1 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==1 and rows[0]['step']==1
for key in ('rl/sign_advantage_abs','rl/sign_all_fail_group_fraction',
            'rl/sign_all_pass_group_fraction','rl/sign_mixed_group_fraction'):
    assert key in rows[0]
assert rows[0]['rl/active_group_fraction']==1.0
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  train_arm "$arm" "${SIGN_COEF[$arm]}"
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$RUN_ROOT/arms/$arm" "$RUN_ROOT/arms/$arm/step_$step" \
      "$step" "${SIGN_COEF[$arm]}"
    evaluate_one "$arm" 32 "$RUN_ROOT/arms/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm in ('scalar','hybrid','sign'):
    for p in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'],-r['rl_step'])
winner=max(rows,key=key); scalar=max((r for r in rows if r['arm']=='scalar'),key=key)
gate=winner['arm']!='scalar' and winner['pass@2']>scalar['pass@2']
summary={'protocol':'fixed-baseline binary exact-verifier Sign screen',
 'selection':'pass@2,p1,p5,p10,cell; earliest step breaks ties','rows':rows,
 'winner':winner,'matched_scalar_control':scalar,'airv128_gate_passed':gate}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

GATE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["airv128_gate_passed"]))' "$RUN_ROOT/summary.json")"
if test "$GATE" -eq 1; then
  WINNER_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/winner.json")"
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
  SCALAR_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["matched_scalar_control"]["rl_step"])' "$RUN_ROOT/summary.json")"
  evaluate_one "$WINNER_ARM" 128 "$RUN_ROOT/arms/$WINNER_ARM/step_$WINNER_STEP" "$WINNER_STEP"
  evaluate_one scalar 128 "$RUN_ROOT/arms/scalar/step_$SCALAR_STEP" "$SCALAR_STEP"
fi

touch "$RUN_ROOT/BINARY_SIGN_RL_COMPLETE"
echo "[$(date -Is)] fixed-baseline binary Sign RL screen complete"
