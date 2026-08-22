#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
OPTIMIZER_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_adamw_full_eval_20260808"
CONJOINT_RL_RUN="$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810"
EARLY_FOCUS_RUN="$BASE/runs/drm_w2048_conjoint50k_early_step_focus_rl_20260810"
DPR_RUN="$BASE/runs/drm_w2048_conjoint50k_denoising_process_reward_diagnostic_20260810"
DPR_RL_RUN="$BASE/runs/drm_w2048_conjoint50k_dpr_rl_20260810"
FULLSUITE_DPS_RUN="$BASE/runs/drm_w2048_conjoint50k_dps_fullsuite_20260810"
FULLSUITE_RLDF_RUN="$BASE/runs/drm_w2048_conjoint50k_rldf_fullsuite_20260810"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_denoising_progress_rl_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
MILESTONES=(25 50 75 100 125 150 175 200)
EVAL_BATCH=192
EVAL_SEED=20260808

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The matched conjoint evaluation and its direct 2x2 RL-transfer factorial are
# the priority handoff. This arm begins only after that causal interaction is
# complete, preserving a single GPU-producing queue frontier.
while ! test -f "$CONJOINT_RL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for conjoint-by-RL transfer factorial"
  sleep 30
done
while ! test -f "$EARLY_FOCUS_RUN/EARLY_STEP_FOCUS_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for early-step-focus RL ablation"
  sleep 30
done
while ! test -f "$DPR_RUN/DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE"; do
  echo "[$(date -Is)] waiting for denoising-process-reward diagnostic"
  sleep 30
done
while ! test -f "$DPR_RL_RUN/DPR_RL_TERMINAL"; do
  echo "[$(date -Is)] waiting for conditional denoising-process-reward RL arm"
  sleep 30
done
while ! test -f "$FULLSUITE_DPS_RUN/DPS_FULLSUITE_TERMINAL"; do
  echo "[$(date -Is)] waiting for current-source full-suite DPS experiment"
  sleep 30
done
while ! test -f "$FULLSUITE_RLDF_RUN/RLDF_FULLSUITE_TERMINAL"; do
  echo "[$(date -Is)] waiting for current-source full-suite RLDF experiment"
  sleep 30
done

if ! test -f "$RUN_ROOT/DENOISING_PROGRESS_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py -k denoising_progress
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  touch "$RUN_ROOT/DENOISING_PROGRESS_PREFLIGHT_COMPLETE"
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
  if test -s "$RUN_ROOT/arm/step_200"; then
    echo "[$(date -Is)] reusing complete denoising-progress checkpoint"
  else
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_dps01_g4_v2_b8_s200_seed820081 \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --denoising-progress-coef 0.1 \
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

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$OPTIMIZER_RUN" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior,opt=map(Path,sys.argv[1:]); rows=[]
for p in sorted((root/'evals/random/airv32').glob('step_*/metrics.json')):
    x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
    rows.append({'arm':'denoising_progress_0.1','rl_step':step,'checkpoint':x['checkpoint'],
        **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
winner=max(rows,key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy']))
baselines={'control':json.loads((prior/'airv32_summary.json').read_text())['control'],
           'adam_atan2':json.loads((prior/'winner.json').read_text()),
           'optimizer_winner':json.loads((opt/'winner.json').read_text())}
summary={'protocol':'DACA-style self-generated denoising progress modulation coefficient 0.1',
         'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell',
         'rows':rows,'winner':winner,'baselines':baselines}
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

touch "$RUN_ROOT/DENOISING_PROGRESS_RL_COMPLETE"
echo "[$(date -Is)] denoising-progress RL screen complete winner_step=$WINNER_STEP"
