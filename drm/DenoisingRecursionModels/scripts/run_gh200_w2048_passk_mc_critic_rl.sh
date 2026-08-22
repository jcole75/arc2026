#!/usr/bin/env bash
set -euo pipefail

# SR-PPO-inspired Monte-Carlo Pass@4 prefix critic for DRM. The disposable
# head is calibrated from exact terminal outcomes and its adjacent boundary
# value changes replace 10% of ordinary terminal policy credit. Serialized
# behind the fixed-Sign screen and compared with the earlier matched GAE head.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_passk_mc_critic_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="$BASE/runs/drm_w2048_step1600k_ttt5k_binary_sign_rl_20260810"
PRIOR_RL="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
PRIOR_CRITIC="$BASE/runs/drm_w2048_step1600k_ttt5k_path_critic_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_passk_mc_critic_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(50 100 150 200)
EVAL_BATCH=192
EVAL_SEED=20260808
RL_SEED=820081
PASS_K=4

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/BINARY_SIGN_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for fixed-Sign RL predecessor"
  sleep 60
done
test -s "$PRIOR_CRITIC/winner.json" || {
  echo "matched GAE critic result is missing: $PRIOR_CRITIC/winner.json" >&2
  exit 1
}

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'pass_k or passk or critic_gae or path_state'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_passk_mc_critic_rl.sh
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
paper=https://arxiv.org/abs/2606.25451
protocol=Monte-Carlo Pass@4 exact prefix critic; adjacent retained-boundary progress plus terminal correction
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
terminal_label=binary exact grid verifier
critic_head=disposable 256-wide MLP over frozen path features
critic_target=direct q_pass4; inverse transformed q_pass1 receives BCE plus Brier
critic_prompt_anchor=earliest retained boundary coefficient 1
critic_terminal_correction=1
critic_policy_coefficient=0.1 convex replacement of terminal credit
critic_inference=discarded
matched_gae_control=$PRIOR_CRITIC
rl_steps=200
rl_prompt_batch=8
rl_group_size=4
rl_augmentation_views=2
rl_learning_rate=1e-6
rl_optimizer=adam_atan2
critic_learning_rate=3e-4
sft_coefficient=0.25
position_coefficient=1
entropy_coefficient=0.001
gradient_boundaries=4
seed=$RL_SEED
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
confirmation=conditional AIRV128 when Pass@4 critic beats both scalar and GAE-critic pass@2
EOF

validate_checkpoint() {
  local checkpoint="$1" step="$2"
  test -s "$checkpoint" && test -s "$RUN_ROOT/arm/critic_step_$step.pt" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" \
    "$RUN_ROOT/arm/critic_step_$step.pt" "$step" "$SOURCE_CHECKPOINT" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,meta_path,critic_path,step,source=sys.argv[1:]
m=json.load(open(meta_path))
assert m['load_checkpoint']==source
assert m['critic_credit_mode']=='passk_mc_exact'
assert int(m['critic_pass_k'])==4
assert float(m['critic_gae_coef'])==0.1
assert float(m['critic_brier_coef'])==1
assert float(m['critic_terminal_correction_coef'])==1
assert m['critic_pass_k_terminal_label']=='binary_exact_grid_verifier'
assert m['critic_pass_k_head_deployed'] is False
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
c=torch.load(critic_path,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(c['step'])==int(step)
assert c['credit_mode']=='passk_mc_exact' and int(c['pass_k'])==4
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

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke"
  if ! test -s "$smoke/step_1"; then
    test ! -e "$smoke/rl_run.json" || { echo "incomplete smoke exists" >&2; exit 1; }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name passk_mc_critic_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --critic-gae-coef 0.1 --critic-credit-mode passk_mc_exact \
      --critic-pass-k "$PASS_K" --critic-brier-coef 1 \
      --critic-prompt-anchor-coef 1 --critic-terminal-correction-coef 1 \
      --critic-hidden-size 256 --critic-learning-rate 3e-4 --critic-epochs 1 \
      --optimizer adam_atan2 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --gradient-boundaries 2 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
r=json.loads(open(sys.argv[1]).readline())
for k in ('critic/pass_k_value_mean','critic/pass_k_terminal_residual_abs',
          'critic/pass_k_probability','critic/induced_pass_one_probability',
          'critic/bce','critic/brier'):
    assert k in r
assert r['step']==1
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

if ! validate_checkpoint "$RUN_ROOT/arm/step_200" 200 2>/dev/null; then
  test ! -e "$RUN_ROOT/arm/rl_run.json" || {
    echo "incomplete Pass@K critic arm exists; refusing overwrite" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_pass4_mc_critic01_seed${RL_SEED} \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1 --local-advantage-coef 1 \
      --critic-gae-coef 0.1 --critic-credit-mode passk_mc_exact \
      --critic-pass-k "$PASS_K" --critic-brier-coef 1 \
      --critic-prompt-anchor-coef 1 --critic-terminal-correction-coef 1 \
      --critic-hidden-size 256 --critic-learning-rate 3e-4 --critic-epochs 1 \
      --optimizer adam_atan2 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval 50 --checkpoint-keep 4 --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
fi

for step in "${MILESTONES[@]}"; do
  validate_checkpoint "$RUN_ROOT/arm/step_$step" "$step"
  evaluate_one 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RL" "$PRIOR_CRITIC" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior,critic=map(Path,sys.argv[1:]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'pass4_mc_critic_0.1','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'],-r['rl_step'])
winner=max(rows,key=key)
control=json.loads((prior/'airv32_summary.json').read_text())['control']
gae=json.loads((critic/'winner.json').read_text())
gate=winner['pass@2']>max(float(control['pass@2']),float(gae['pass@2']))
summary={'protocol':'Monte-Carlo Pass@4 exact prefix critic coefficient 0.1',
 'selection':'pass@2,p1,p5,p10,cell; earliest step breaks ties',
 'rows':rows,'winner':winner,'scalar_control':control,'matched_gae_critic':gae,
 'airv128_gate_passed':gate}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

GATE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["airv128_gate_passed"]))' "$RUN_ROOT/summary.json")"
if test "$GATE" -eq 1; then
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
  evaluate_one 128 "$RUN_ROOT/arm/step_$WINNER_STEP" "$WINNER_STEP"
fi

touch "$RUN_ROOT/PASSK_MC_CRITIC_RL_COMPLETE"
echo "[$(date -Is)] Monte-Carlo Pass@4 critic RL screen complete"
