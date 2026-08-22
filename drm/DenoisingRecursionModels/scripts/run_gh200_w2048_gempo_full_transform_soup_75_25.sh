#!/usr/bin/env bash
set -Eeuo pipefail
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_gempo_full_transform_soup_75_25_20260812}"
CKPT247="$BASE/runs/drm_w2048_gempo_full_transform_pool_seed820247_20260812/arm/step_50"
CKPT249="$BASE/runs/drm_w2048_gempo_full_transform_pool_seed820249_20260812/arm/step_50"
SOUP="$RUN/checkpoint/step_50_soup"
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
mkdir -p "$RUN/checkpoint" "$RUN/eval_airv8" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM
cd "$ROOT"
export PYTHONPATH="$ROOT" DISABLE_COMPILE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
if ! test -s "$SOUP"; then
  "$PY" scripts/average_model_checkpoints.py \
    --input "$CKPT247" --expected-sha256 e0b15d9094bd76f05c2c72480539c95619375d1a00ff594e12c9a2b206ec109e --weight 0.75 \
    --input "$CKPT249" --expected-sha256 36ebce7729eb1856958fbb767aea58741c014a16218d80b14022f38e1c4251a6 --weight 0.25 \
    --output "$SOUP"
fi
if ! test -s "$RUN/eval_airv8/step_50/metrics.json"; then
  "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$SOUP" \
    --output-dir "$RUN/eval_airv8" --step 50 global_batch_size=192 \
    "data_paths=[$DATA]" "data_paths_test=[$DATA]" eval_seed=20260810 \
    arch.diffusion_inference_confidence_masking=false \
    'evaluators.0.pass_Ks=[1,2,5,8]' +evaluators.0.save_view_diagnostics=true
fi
"$PY" - "$RUN" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); p=root/'eval_airv8/step_50'; m=json.load(open(p/'metrics.json'))['metrics']
q=json.load(open(p/'evaluators/ARC/candidate_diagnostics.json'))['queries']; ckpt=root/'checkpoint/step_50_soup'
x={'status':'complete','method':'75/25 arithmetic model-state soup','inputs':[820247,820249],
   'combined':{k:float(m[f'ARC/{k}']) for k in ('pass@1','pass@2','pass@5','pass@8')},
   'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':float(m['all']['shape_accuracy']),
   'oracle_coverage':sum(v.get('correct_rank') is not None for v in q),
   'checkpoint':str(ckpt),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest()}
(root/'summary.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
PY_SUMMARY
rm -f "$RUN/BLOCKED"; touch "$RUN/COMPLETE"
echo "[$(date -Is)] 75/25 GeMPO soup AIRV-8 complete"
