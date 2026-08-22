#!/usr/bin/env bash
set -euo pipefail

# Isolate Stepwise-Flow-GRPO's joint time/group gain normalization from the
# existing adjacent-one-shot control. This launcher is staged but deliberately
# not inserted ahead of the active conjoint and prespecified RL queues.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_stepwise_flow_joint_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="$BASE/runs/drm_w2048_step1600k_ttt5k_tp_grpo_inspired_rl_20260810"
PRIOR_RL="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_stepwise_flow_joint_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(50 100 150 200)
RL_SEED=820082
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another Stepwise-Flow joint launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$PREDECESSOR/TP_GRPO_INSPIRED_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for adjacent/turning-point predecessor"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] CUDA compute process present; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# shellcheck disable=SC1091
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$PREDECESSOR/summary.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'joint_stepwise or turning_point or stepwise_effective'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_stepwise_flow_joint_rl.sh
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

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2603.28718
protocol=joint time-and-group normalization of adjacent one-shot denoising gains
fidelity=bounded categorical adaptation over four retained boundaries
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
matched_baseline=$PREDECESSOR/arms/adjacent_one_shot
matched_seed=$RL_SEED
training_split=support-derived train only
query_split=held-out evaluation only
completion_baseline=current-policy greedy one-shot fill of masked cells
gain=next retained completion reward minus current; terminal closes last interval
normalization=per prompt/view jointly over four boundaries and four rollout members
temporal_diagnostics=first/last mean absolute gain; max/min gain ratio; max-gain boundary fraction
rl_steps=200
prompt_batch=8
group_size=4
augmentation_views=2
optimizer=adam_atan2
learning_rate=1e-6
sft_coefficient=0.25
position_coefficient=1
entropy_coefficient=0.001
gradient_boundaries=4
gradient_boundary_selection=stratified_uniform_all
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
EOF

validate_checkpoint() {
  local checkpoint="$1" step="$2"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" "$step" \
    "$SOURCE_CHECKPOINT" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,meta_path,step,source=sys.argv[1:]
m=json.load(open(meta_path))
assert m['load_checkpoint']==source
assert m['stepwise_credit_mode']=='joint_adjacent_one_shot'
assert float(m['stepwise_advantage_coef'])==1
assert m['gradient_boundary_selection']=='stratified_uniform_all'
assert int(m['gradient_boundaries'])==4
assert int(m['seed'])==820082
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

if ! test -f "$RUN_ROOT/arm/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/arm/smoke"
  if ! test -s "$smoke/step_1"; then
    test ! -e "$smoke/rl_run.json" || {
      echo "incomplete smoke exists: $smoke" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name stepwise_flow_joint_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --stepwise-advantage-coef 1 \
      --stepwise-credit-mode joint_adjacent_one_shot \
      --optimizer adam_atan2 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --gradient-boundaries 4 \
      --gradient-boundary-selection stratified_uniform_all \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
r=json.loads(open(sys.argv[1]).readline())
for key in ('rl/stepwise_joint_gain','rl/stepwise_joint_advantage',
            'rl/stepwise_joint_std','rl/stepwise_joint_active_fraction',
            'rl/stepwise_joint_boundary_abs_ratio',
            'rl/stepwise_joint_max_abs_boundary_fraction'):
    assert key in r,key
assert r['step']==1
PY_SMOKE
  touch "$RUN_ROOT/arm/CUDA_SMOKE_COMPLETE"
fi

if ! validate_checkpoint "$RUN_ROOT/arm/step_200" 200 2>/dev/null; then
  test ! -e "$RUN_ROOT/arm/rl_run.json" || {
    echo "incomplete joint-gain arm exists: $RUN_ROOT/arm" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_stepwise_flow_joint_seed${RL_SEED} \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --stepwise-advantage-coef 1 \
      --stepwise-credit-mode joint_adjacent_one_shot \
      --optimizer adam_atan2 --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 \
      --gradient-boundary-selection stratified_uniform_all \
      --checkpoint-interval 50 --checkpoint-keep 4 --max-grad-norm 1 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
fi

for step in "${MILESTONES[@]}"; do
  validate_checkpoint "$RUN_ROOT/arm/step_$step" "$step"
  evaluate_one 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PREDECESSOR" "$PRIOR_RL" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,predecessor,prior=map(Path,sys.argv[1:]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'joint_adjacent_one_shot','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
tp=json.loads((predecessor/'summary.json').read_text())
adjacent=tp['winners']['adjacent_one_shot']
control=json.loads((prior/'airv32_summary.json').read_text())['control']
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'],-r['rl_step'])
winner=max(rows,key=key)
gate=winner['pass@2']>float(adjacent['pass@2']) and winner['pass@2']>=float(control['pass@2'])
summary={'paper':'https://arxiv.org/abs/2603.28718',
 'protocol':'joint time/group normalization versus matched per-boundary adjacent-gain control',
 'fidelity':'four retained categorical one-shot boundaries',
 'rows':rows,'winner':winner,'matched_adjacent_winner':adjacent,
 'scalar_control':control,'airv128_gate_passed':gate}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

GATE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["airv128_gate_passed"]))' "$RUN_ROOT/summary.json")"
if test "$GATE" -eq 1; then
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["rl_step"])' "$RUN_ROOT/summary.json")"
  evaluate_one 128 "$RUN_ROOT/arm/step_$WINNER_STEP" "$WINNER_STEP"
fi

touch "$RUN_ROOT/STEPWISE_FLOW_JOINT_RL_COMPLETE"
echo "[$(date -Is)] joint time/group Stepwise-Flow-GRPO ablation complete"
