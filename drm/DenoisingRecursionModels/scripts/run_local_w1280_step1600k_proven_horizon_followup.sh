#!/usr/bin/env bash
set -Eeuo pipefail

# Cheap post-anchor horizon check: evaluate the already materialized step-2500
# EMA at AIRV-8, compare direct 50-query scores with step 3500, and confirm the
# better endpoint at AIRV-32. This performs no additional TTT.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
PARENT="${DRM_PARENT_RUN:-$EXT/arc2026-runs/drm_w1280_step1600k_proven_adamatan2_20260813}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_step1600k_proven_horizon_20260813}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
SOLUTIONS=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
while ! test -f "$PARENT/COMPLETE"; do sleep 30; done
test -s "$PARENT/summary.json" && test -s "$PARENT/checkpoints/step_2500"
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

eval_one() {
  local step="$1" airv="$2" checkpoint="$3"
  local out="$RUN/step_${step}/airv${airv}"
  local pass_ks="[1,2,5,8,${airv}]"
  test "$airv" = 8 && pass_ks='[1,2,5,8]'
  test -s "$out/step_${step}/metrics.json" && return 0
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$checkpoint" \
    --output-dir "$out" --step "$step" global_batch_size=128 \
    "data_paths=[$SUITES/aug${airv}]" "data_paths_test=[$SUITES/aug${airv}]" \
    eval_seed=20260803 "evaluators.0.pass_Ks=$pass_ks"
}

eval_one 2500 8 "$PARENT/checkpoints/step_2500"

winner="$($PY - "$PARENT" "$RUN" "$SOLUTIONS" <<'PY_SELECT'
import json,sys
from pathlib import Path
from kaggle_drm_runner import score_submission
parent,run=map(Path,sys.argv[1:3]); sol=json.load(open(sys.argv[3]))
def score(path):
    sub={k.split('::')[-1]:v for k,v in json.load(open(path)).items()}
    return score_submission(sub,sol)
p2500=run/'step_2500/airv8/step_2500/evaluators/ARC/submission.json'
p3500=parent/'airv_ladder/airv8/step_3500/evaluators/ARC/submission.json'
scores={2500:score(p2500),3500:score(p3500)}
winner=max(scores,key=lambda s:(scores[s]['top_2_query_accuracy'],scores[s]['attempt_1_query_accuracy'],-s))
payload={'status':'screen_complete','selection_order':['pass@2','pass@1','fewer_ttt_steps'],
 'scores':{str(k):{'pass@1':v['attempt_1_query_accuracy'],'pass@2':v['top_2_query_accuracy'],
                   'hits@1':v['attempt_1_query_hits'],'hits@2':v['top_2_query_hits']} for k,v in scores.items()},
 'winner_step':winner}
(run/'selection.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(winner)
PY_SELECT
)"

eval_one "$winner" 32 "$PARENT/checkpoints/step_${winner}"
"$PY" - "$RUN" "$SOLUTIONS" "$winner" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
from kaggle_drm_runner import score_submission
run=Path(sys.argv[1]); sol=json.load(open(sys.argv[2])); winner=int(sys.argv[3])
sel=json.load(open(run/'selection.json'))
p=run/f'step_{winner}/airv32/step_{winner}/evaluators/ARC/submission.json'
sub={k.split('::')[-1]:v for k,v in json.load(open(p)).items()}; s=score_submission(sub,sol)
sel.update({'status':'complete','winner_airv32':{'pass@1':s['attempt_1_query_accuracy'],
 'pass@2':s['top_2_query_accuracy'],'hits@1':s['attempt_1_query_hits'],'hits@2':s['top_2_query_hits'],
 'submission_path':str(p)}})
(run/'summary.json').write_text(json.dumps(sel,indent=2,sort_keys=True)+'\n')
print(json.dumps(sel,indent=2,sort_keys=True))
PY_SUMMARY
touch "$RUN/COMPLETE"
