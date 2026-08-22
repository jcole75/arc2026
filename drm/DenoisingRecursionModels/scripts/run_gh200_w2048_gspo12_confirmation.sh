#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
GSPO4_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_gspo4_rl_20260809"
CRITIC_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_path_critic_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_gspo12_rl_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(25 50 75 100 125 150 175 200)
EVAL_BATCH=192
EVAL_SEED=20260808
POLICY_EPOCHS=12

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Preserve the prespecified queue. This paper-faithful confirmation spends
# twelve updates per rollout batch only after the four-update pilot and the
# critic ablation are complete.
while ! test -f "$GSPO4_RUN/GSPO4_RL_COMPLETE" \
  || ! test -f "$CRITIC_RUN/PATH_CRITIC_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for GSPO-4 and path-critic screens"
  sleep 30
done

if ! test -f "$RUN_ROOT/decision.json"; then
  "$PY" - "$GSPO4_RUN/random_airv32_summary.json" \
    "$RUN_ROOT/decision.json" <<'PY_DECIDE'
import json,sys
from pathlib import Path
source,out=map(Path,sys.argv[1:])
x=json.loads(source.read_text())
w=x['winner']; c=x['baselines']['control']
# Require an exact-rank improvement without sacrificing a higher-priority
# metric. Cell accuracy alone is deliberately insufficient to spend the
# twelve-update confirmation budget.
wrank=(float(w['pass@2']),float(w['pass@1']),float(w['pass@5']))
crank=(float(c['pass@2']),float(c['pass@1']),float(c['pass@5']))
run=wrank>crank and not (
    float(w['pass@2']) < float(c['pass@2'])
    or float(w['pass@1']) < float(c['pass@1'])
)
payload={
    'run_gspo12':run,
    'criterion':'GSPO-4 lexicographically improves random AIRV-32 pass@2/pass@1/pass@5 with no pass@2 or pass@1 regression; cell-only gains do not qualify',
    'gspo4_rank':wrank,
    'control_rank':crank,
    'source_summary':str(source),
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_DECIDE
fi

RUN_GSPO12="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["run_gspo12"] else "false")' "$RUN_ROOT/decision.json")"
if test "$RUN_GSPO12" != true; then
  touch "$RUN_ROOT/GSPO12_SKIPPED" "$RUN_ROOT/GSPO12_DECISION_COMPLETE"
  echo "[$(date -Is)] GSPO-12 skipped because GSPO-4 did not clear the exact-rank gate"
  exit 0
fi

if ! test -f "$RUN_ROOT/GSPO12_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py -k gspo
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  touch "$RUN_ROOT/GSPO12_PREFLIGHT_COMPLETE"
fi

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -f "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_VALIDATE'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); m=x['metrics']; views=int(sys.argv[4])
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_VALIDATE
}

evaluate_one() {
  local remasking="$1" views="$2" checkpoint="$3" step="$4"
  local confidence=false; test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/$remasking/airv$views"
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

if ! test -f "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"; then
  if test ! -s "$RUN_ROOT/arm/step_200"; then
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_gspo12_g4_v2_b8_rollout200_update2400_seed820081 \
      --steps 200 --policy-epochs "$POLICY_EPOCHS" \
      --gspo-clip-low 3e-4 --gspo-clip-high 4e-4 \
      --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --optimizer adam_atan2 --learning-rate 1e-6 \
      --sft-coef 0.25 --position-coef 1.0 --entropy-coef 1e-3 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval 25 --checkpoint-keep 8 \
      --max-grad-norm 1.0 --seed 820081 --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  fi
  touch "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"
fi

for step in "${MILESTONES[@]}"; do
  evaluate_one random 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$POLICY_EPOCHS" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior=map(Path,sys.argv[1:3]); policy_epochs=int(sys.argv[3]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'gspo12','rollout_step':step,'optimizer_updates':step*policy_epochs,
        'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
winner=max(rows,key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy']))
control=json.loads((prior/'airv32_summary.json').read_text())['control']
summary={'protocol':'twelve clipped GSPO inner updates per rollout batch; 200 rollout batches; 2400 optimizer updates',
         'clipping':{'token_and_position_separate':True,'low':3e-4,'high':4e-4},
         'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
         'rows':rows,'winner':winner,'baselines':{'control':control}}
(root/'random_airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rollout_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/arm/step_$WINNER_STEP"
evaluate_one confidence 32 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one confidence 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"

for views in 32 128; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$PRIOR_RUN/evals/confidence_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/confidence/airv$views/step_$WINNER_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/control_vs_winner_confidence_airv$views.json"
done

touch "$RUN_ROOT/GSPO12_RL_COMPLETE" "$RUN_ROOT/GSPO12_DECISION_COMPLETE"
echo "[$(date -Is)] GSPO-12 confirmation complete winner_step=$WINNER_STEP"
