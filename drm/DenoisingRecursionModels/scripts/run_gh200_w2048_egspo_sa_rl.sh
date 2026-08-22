#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
DPS_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_denoising_progress_rl_20260809"
ENTROPY_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_entropy_boundary_rl_20260809"
GDSD_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_gdsd_tlc_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_egspo_sa_rl_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(25 50 75 100 125 150 175 200)
EVAL_BATCH=192
EVAL_SEED=20260808
STEPWISE_COEF=1.0

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Preserve every prespecified arm. This conditional combination is last and
# spends GPU time only if entropy selection or denoising-progress credit has
# already improved an exact-rank metric over the matched control.
while ! test -f "$GDSD_RUN/GDSD_TLC_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for GDSD-TLC RL screen"
  sleep 30
done

if ! test -f "$RUN_ROOT/decision.json"; then
  "$PY" - "$PRIOR_RUN/airv32_summary.json" \
    "$DPS_RUN/random_airv32_summary.json" \
    "$ENTROPY_RUN/random_airv32_summary.json" \
    "$RUN_ROOT/decision.json" <<'PY_DECIDE'
import json,sys
from pathlib import Path
prior,dps_path,entropy_path,out=map(Path,sys.argv[1:])
control=json.loads(prior.read_text())['control']
dps=json.loads(dps_path.read_text())['winner']
entropy=json.loads(entropy_path.read_text())['winner']
def clears(row):
    rank=tuple(float(row[f'pass@{k}']) for k in (2,1,5))
    base=tuple(float(control[f'pass@{k}']) for k in (2,1,5))
    return rank>base and rank[0]>=base[0] and rank[1]>=base[1]
payload={
    'run_egspo_sa':clears(dps) or clears(entropy),
    'criterion':'DPS or entropy-top-k lexicographically improves random AIRV-32 pass@2/pass@1/pass@5 with no pass@2 or pass@1 regression',
    'control':{f'pass@{k}':control[f'pass@{k}'] for k in (1,2,5)},
    'dps':{f'pass@{k}':dps[f'pass@{k}'] for k in (1,2,5)},
    'entropy':{f'pass@{k}':entropy[f'pass@{k}'] for k in (1,2,5)},
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_DECIDE
fi

RUN_EGSPO="$($PY -c 'import json,sys; print("true" if json.load(open(sys.argv[1]))["run_egspo_sa"] else "false")' "$RUN_ROOT/decision.json")"
if test "$RUN_EGSPO" != true; then
  touch "$RUN_ROOT/EGSPO_SA_SKIPPED" "$RUN_ROOT/EGSPO_SA_DECISION_COMPLETE"
  echo "[$(date -Is)] EGSPO-SA skipped because neither prerequisite cleared the exact-rank gate"
  exit 0
fi

if ! test -f "$RUN_ROOT/EGSPO_SA_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k "stepwise or entropy"
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  touch "$RUN_ROOT/EGSPO_SA_PREFLIGHT_COMPLETE"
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
      --run-name drm_w2048_ttt5k_egspo_sa_l1_g4_v2_b8_s200_seed820081 \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --stepwise-advantage-coef "$STEPWISE_COEF" \
      --optimizer adam_atan2 --learning-rate 1e-6 \
      --sft-coef 0.25 --position-coef 1.0 --entropy-coef 1e-3 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --gradient-boundary-selection entropy_topk \
      --checkpoint-interval 25 --checkpoint-keep 8 \
      --max-grad-norm 1.0 --seed 820081 --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  fi
  touch "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"
fi

for step in "${MILESTONES[@]}"; do
  evaluate_one random 32 "$RUN_ROOT/arm/step_$step" "$step"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$ENTROPY_RUN" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior,entropy=map(Path,sys.argv[1:]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'egspo_sa_lambda1','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
winner=max(rows,key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy']))
control=json.loads((prior/'airv32_summary.json').read_text())['control']
entropy_winner=json.loads((entropy/'winner.json').read_text())
summary={'protocol':'EGSPO-SA adaptation: entropy-top-k boundaries and terminal + lambda*(terminal-greedy-one-shot) group-relative credit',
         'adaptation_warning':'batch-mean shared top-k boundaries and DRM token-plus-position policy; not an exact paper reproduction',
         'lambda':1.0,
         'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
         'rows':rows,'winner':winner,
         'baselines':{'control':control,'entropy_topk':entropy_winner}}
(root/'random_airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/arm/step_$WINNER_STEP"
evaluate_one confidence 32 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one confidence 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"

for views in 32 128; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$PRIOR_RUN/evals/confidence_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/confidence/airv$views/step_$WINNER_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/control_vs_winner_confidence_airv$views.json"
done

touch "$RUN_ROOT/EGSPO_SA_RL_COMPLETE" "$RUN_ROOT/EGSPO_SA_DECISION_COMPLETE"
echo "[$(date -Is)] EGSPO-SA screen complete winner_step=$WINNER_STEP"
