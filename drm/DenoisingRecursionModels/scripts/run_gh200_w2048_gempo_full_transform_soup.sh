#!/usr/bin/env bash
set -Eeuo pipefail

# Arithmetic model-state average of the two AIRV-8-replicating GeMPO seeds.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_gempo_full_transform_soup_247_249_20260812}"
CKPT247="$BASE/runs/drm_w2048_gempo_full_transform_pool_seed820247_20260812/arm/step_50"
CKPT249="$BASE/runs/drm_w2048_gempo_full_transform_pool_seed820249_20260812/arm/step_50"
SHA247=e0b15d9094bd76f05c2c72480539c95619375d1a00ff594e12c9a2b206ec109e
SHA249=36ebce7729eb1856958fbb767aea58741c014a16218d80b14022f38e1c4251a6
SOUP="$RUN/checkpoint/step_50_soup"
DATA8="$BASE/data/arc15_hard20_arc2_holdout30_aug8_seed20260810"
DATA32="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval

mkdir -p "$RUN/checkpoint" "$RUN/evals" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; echo "$(date -Is) status=$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM
cd "$ROOT"
export PYTHONPATH="$ROOT" DISABLE_COMPILE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"

if ! test -s "$SOUP"; then
  "$PY" scripts/average_model_checkpoints.py \
    --input "$CKPT247" --expected-sha256 "$SHA247" --weight 0.5 \
    --input "$CKPT249" --expected-sha256 "$SHA249" --weight 0.5 \
    --output "$SOUP"
fi

evaluate() {
  local views="$1" seed="$2" data="$3" tag="$4"
  local out="$RUN/evals/$tag"
  local passks='[1,2,5,8]'
  test "$views" = 8 || passks='[1,2,5,8,10,16,32]'
  if ! test -s "$out/step_50/metrics.json"; then
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOUP" --output-dir "$out" --step 50 global_batch_size=192 \
      "data_paths=[$data]" "data_paths_test=[$data]" eval_seed="$seed" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=$passks" \
      +evaluators.0.save_view_diagnostics=true
  fi
}

evaluate 8 20260810 "$DATA8" airv8_seed20260810

# Query labels are used only after AIRV-8 generation to decide whether the soup
# deserves the more expensive robustness confirmation.
PROMOTE="$($PY - "$RUN/evals/airv8_seed20260810/step_50" <<'PY_GATE'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
m=json.load(open(p/'metrics.json'))['metrics']
q=json.load(open(p/'evaluators/ARC/candidate_diagnostics.json'))['queries']
covered=sum(x.get('correct_rank') is not None for x in q)
print(int(float(m['ARC/pass@2']) >= 0.26666666666666666 and covered >= 15))
PY_GATE
)"
if test "$PROMOTE" = 1; then
  evaluate 32 20260810 "$DATA32" airv32_seed20260810
  evaluate 32 20260812 "$DATA32" airv32_seed20260812
fi

"$PY" - "$RUN" "$PROMOTE" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); promoted=bool(int(sys.argv[2]))
rows=[]
for p in sorted((root/'evals').glob('*/step_50/metrics.json')):
    m=json.load(open(p))['metrics']
    q=json.load(open(p.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
    rows.append({'arm':p.parents[1].name,
      'combined':{k:float(m[f'ARC/{k}']) for k in ('pass@1','pass@2','pass@5','pass@8') if f'ARC/{k}' in m},
      'cell_accuracy':float(m['all']['accuracy']),
      'shape_accuracy':float(m['all']['shape_accuracy']),
      'oracle_coverage':sum(x.get('correct_rank') is not None for x in q)})
ckpt=root/'checkpoint/step_50_soup'
payload={'status':'complete','method':'50/50 arithmetic model-state soup',
 'inputs':[820247,820249],'airv32_promoted':promoted,'rows':rows,
 'checkpoint':str(ckpt),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest()}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_SUMMARY
rm -f "$RUN/BLOCKED"; touch "$RUN/COMPLETE"
echo "[$(date -Is)] GeMPO full-transform soup evaluation complete"
