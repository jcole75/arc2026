#!/usr/bin/env bash
set -Eeuo pipefail

# Near-compute-matched larger-prompt-batch test for full-transform GeMPO.
# Batch 16 was rejected by an exact first-step CUDA preflight at 94.0/94.5 GiB.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="$BASE/runs/drm_w2048_gempo_reduced_dev50_20260812"
SHORT="$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812"
SEED="${DRM_RL_SEED:?set DRM_RL_SEED}"
RUN="${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"
SOURCE="$SHORT/checkpoints/step_400_raw"
SOURCE_CONFIG="$SHORT/checkpoints/all_config.yaml"
DATA="$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811"
EVAL8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval

mkdir -p "$RUN/arm" "$RUN/eval_airv8" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

bash -n scripts/run_gh200_w2048_gempo_full_transform_large_batch.sh
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_w2048_gempo_full_transform_large_batch_launcher.py \
  tests/test_drm_rl.py tests/test_train_drm_rl.py tests/test_train_drm_rl_views.py \
  -k 'gempo or transform_augmented or row_aligned or large_batch'
test -f "$PARENT/TRANSFORM_POOL_CONFIRMED"
"$PY" scripts/validate_short_horizon_ttt_source.py "$SHORT/source.json" \
  --minimum-examples 24000 --maximum-examples 27000
case "$SEED" in 820251|820252) ;; *) echo "unexpected seed $SEED" >&2; exit 2;; esac

if ! test -s "$RUN/arm/step_33"; then
  test ! -e "$RUN/arm/rl_run.json" || { echo "refusing incomplete trajectory" >&2; exit 1; }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN/wandb" \
    "$PY" -u train_drm_rl.py --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/arm" \
      --run-name "w2048_gempo_full_transform_large_batch_seed${SEED}" \
      --steps 33 --policy-epochs 1 --prompt-batch-size 12 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --view-credit-mode transform_pooled --view-pool-normalization group_std \
      --generalization-advantage-coef 0 --local-advantage-coef 1 \
      --gradient-boundaries 1 --gradient-boundary-selection random_uniform_all \
      --wd1-mask-samples 1 --optimizer adamw --learning-rate 1.5e-6 \
      --sft-coef 0 --position-coef 0 --entropy-coef 0 --on-policy-elbo-coef 0 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --checkpoint-interval 33 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$SEED" --disable-compile --token-objective gempo \
      --gempo-temperature 2 --gempo-negative-floor 0 \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
fi

CHECKPOINT="$RUN/arm/step_33"
METRICS="$RUN/eval_airv8/step_33/metrics.json"
"$PY" - "$RUN/arm/rl_run.json" <<'PY_META'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['steps']==33 and x['prompt_batch_size']==12 and x['group_size']==4
assert x['augmentation_views']==2 and x['augmentation_view_mode']=='full'
assert x['view_credit_mode']=='transform_pooled' and x['token_objective']=='gempo'
assert abs(x['learning_rate']-1.5e-6)<1e-15
PY_META
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" \
    --output-dir "$RUN/eval_airv8" --step 33 global_batch_size=192 \
    "data_paths=[$EVAL8]" "data_paths_test=[$EVAL8]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
fi
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$SHORT/evals/raw/step_400/evaluators/ARC/candidate_diagnostics.json" \
  --treatment "$RUN/eval_airv8/step_33/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN/source_vs_large_batch_paired_rank.json"

"$PY" - "$SHORT/summary.json" "$METRICS" "$CHECKPOINT" "$RUN" "$SEED" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
source=json.load(open(sys.argv[1]))['winner']; metrics=Path(sys.argv[2]); checkpoint=Path(sys.argv[3]); root=Path(sys.argv[4]); seed=int(sys.argv[5])
m=json.load(open(metrics))['metrics']; q=json.load(open(metrics.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
x={'status':'complete','scope':'reduced dev50 AIRV-8','seed':seed,
 'objective':'near-compute-matched large-prompt-batch full-transform GeMPO',
 'compute':{'steps':33,'prompt_batch_size':12,'group_size':4,'augmentation_views':2,'rollout_rows_per_update':96,'total_rollout_rows':3168,
            'baseline_total_rollout_rows':3200,'batch16_preflight':'OOM at 94.0/94.5 GiB'},
 'settings':{'optimizer':'adamw','learning_rate':1.5e-6,'token_objective':'gempo','gempo_temperature':2},
 'source':{'combined':source['combined'],'covered':source['oracle_queries']},
 'result':{'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
   'combined':{f'pass@{k}':float(m[f'ARC/pass@{k}']) for k in (1,2,5,8)},
   'arc15_hard20':{f'pass@{k}':float(m[f'ARC/arc15_hard20/pass@{k}']) for k in (1,2,5,8)},
   'arc2_holdout30':{f'pass@{k}':float(m[f'ARC/arc2_holdout30/pass@{k}']) for k in (1,2,5,8)},
   'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':float(m['all']['shape_accuracy']),
   'covered':sum(v.get('correct_rank') is not None for v in q)}}
(root/'summary.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
PY_SUMMARY
find "$RUN/arm" -type f -name 'training_state_step_*.pt' -delete
rm -f "$RUN/BLOCKED"; touch "$RUN/COMPLETE"
echo "[$(date -Is)] large-batch full-transform GeMPO complete"
