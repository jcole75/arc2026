#!/usr/bin/env bash
set -Eeuo pipefail

# Equal-forward-count, label-free cross-view product readout on the clean
# selected W1280 TTT horizon.  The matched vote-ranked AIRV-32 result already
# exists in the parent; only evaluator readout changes here.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
ANCHOR="${DRM_ANCHOR_RUN:-$EXT/arc2026-runs/drm_w1280_step1600k_proven_adamatan2_20260813}"
PARENT="${DRM_HORIZON_RUN:-$EXT/arc2026-runs/drm_w1280_step1600k_proven_horizon_20260813}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_step1600k_selected_view_product_20260813}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
SOLUTIONS=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
while ! test -f "$PARENT/COMPLETE"; do sleep 30; done
steps="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner_step"])' "$PARENT/selection.json")"
checkpoint="$ANCHOR/checkpoints/step_$steps"
baseline="$PARENT/step_${steps}/airv32/step_${steps}"
test -s "$checkpoint" && test -s "$baseline/metrics.json"

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if ! test -s "$RUN/eval/step_${steps}/metrics.json"; then
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" \
    --output-dir "$RUN/eval" --step "$steps" global_batch_size=128 \
    "data_paths=[$SUITES/aug32]" "data_paths_test=[$SUITES/aug32]" \
    eval_seed=20260803 +evaluators.0.candidate_ranking=view_product \
    'evaluators.0.pass_Ks=[1,2,5,8,16,32]'
fi

"$PY" - "$baseline" "$RUN/eval/step_${steps}" "$RUN/summary.json" "$SOLUTIONS" <<'PY'
import json,sys
from pathlib import Path
from kaggle_drm_runner import score_submission
baseline,product,output,solutions=map(Path,sys.argv[1:])
sol=json.load(open(solutions))
def direct(root):
    sub={k.split('::')[-1]:v for k,v in json.load(open(root/'evaluators/ARC/submission.json')).items()}
    x=score_submission(sub,sol)
    return {'pass@1':x['attempt_1_query_accuracy'],'pass@2':x['top_2_query_accuracy'],
            'hits@1':x['attempt_1_query_hits'],'hits@2':x['top_2_query_hits']}
bdiag=json.load(open(baseline/'evaluators/ARC/candidate_diagnostics.json'))
pdiag=json.load(open(product/'evaluators/ARC/candidate_diagnostics.json'))
assert bdiag['candidate_ranking']=='votes' and pdiag['candidate_ranking']=='view_product'
assert pdiag['view_product_readout']['uses_query_labels'] is False
assert pdiag['view_product_readout']['additional_model_forwards']==0
payload={'status':'complete','airv':32,'equal_model_forward_count':True,
         'baseline_votes':direct(baseline),'view_product':direct(product),
         'selection_note':'research comparison uses holdout labels; readout itself is label-free'}
output.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W1280 selected-horizon view-product readout complete"
