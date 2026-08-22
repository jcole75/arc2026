#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_step1600k_ttt5k_rl_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
TOKEN_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_token_exact_rl_20260808"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_confidence_rl_replication_20260809}"
SOURCE_CONFIG="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH=192
EVAL_SEED=20260808
RL_SEED=20260809

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$TOKEN_RUN/TOKEN_EXACT_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for token-exact screen"
  sleep 30
done

metrics_valid() {
  local path="$1" checkpoint="$2" views="$3"
  test -f "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$views" <<'PY_VALIDATE'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==200; m=x['metrics']; views=int(sys.argv[3])
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
PY_VALIDATE
}

evaluate_one() {
  local views="$1" checkpoint="$RUN_ROOT/arm/step_200"
  local out="$RUN_ROOT/evals/confidence/airv$views"
  local metrics="$out/step_200/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step 200 \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=true \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$views"
}

if ! test -f "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"; then
  if test -s "$RUN_ROOT/arm/step_200"; then
    echo "[$(date -Is)] reusing complete confidence-replication checkpoint"
  else
    env DISABLE_COMPILE=1 WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_ttt5k_combined_rl_seed20260809_g4_v2_b8_s200 \
      --steps 200 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --local-advantage-coef 1.0 \
      --token-exact-coef 0.0 --optimizer adam_atan2 --learning-rate 1e-6 \
      --sft-coef 0.25 --position-coef 1.0 --entropy-coef 1e-3 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval 200 --checkpoint-keep 1 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
        --wandb-project ARC-2026-DRM-RL
  fi
  touch "$RUN_ROOT/arm/RL_TRAIN_COMPLETE"
fi

evaluate_one 32
evaluate_one 128

for views in 32 128; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$PRIOR_RUN/evals/confidence_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/confidence/airv$views/step_200/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/candidate_rank_comparison_airv$views.json"
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); prior=Path(sys.argv[2]); rows=[]
for views in (32,128):
    p=root/f'evals/confidence/airv{views}/step_200/metrics.json'; x=json.loads(p.read_text()); m=x['metrics']
    rows.append({'training_seed':20260809,'eval_seed':20260808,'rl_step':200,'airv_views':views,
       **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,views)},
       'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
controls={}
for r in json.loads((prior/'final_summary.json').read_text()):
    if r['remasking']=='confidence' and r['arm']=='control': controls[str(r['airv_views'])]=r
summary={'protocol':'prespecified step-200 replication; training seed 20260809; fixed eval seed 20260808',
         'original_training_seed':820081,'controls':controls,'replication':rows}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/RL_REPLICATION_COMPLETE"
echo "[$(date -Is)] confidence RL seed replication complete"
