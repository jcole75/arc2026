#!/usr/bin/env bash
set -Eeuo pipefail

# One bounded AIRV-64 saturation point for the selected width-1280 TTT model.
# This stays on the fixed reduced dev50 cohort and performs no additional TTT.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w1280_step1600k_fullsuite_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PARENT="${DRM_PARENT_RUN:-$BASE/runs/drm_w1280_step1600k_dev50_online_loo_sweep_20260811}"
RUN="${DRM_RUN_ROOT:-$BASE/runs/drm_w1280_step1600k_selected_airv64_20260812}"
CHECKPOINT="$PARENT/final/muon_0015/checkpoints/step_830"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc15hard20_arc2holdout30_eval
DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug64_seed20260810"
ARC2_C="$BASE/data/arc2_holdout30_sources/challenges.json"
ARC2_S="$BASE/data/arc2_holdout30_sources/solutions.json"
ARC15_C="$BASE/data/eval_sources/arc-agi-1-5_eval_set_100_hard_challenges.json"
ARC15_S="$BASE/data/eval_sources/arc-agi-1-5_eval_set_100_hard_solutions.json"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another W1280 AIRV-64 run owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local s=$?; trap - ERR INT TERM; printf '[%s] blocked status=%s\n' "$(date -Is)" "$s" > "$RUN/BLOCKED"; exit "$s"; }
trap blocked ERR INT TERM

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test -f "$PARENT/W1280_STEP1600K_DEV50_ONLINE_LOO_SWEEP_COMPLETE"
test -s "$CHECKPOINT"
bash -n scripts/run_gh200_w1280_selected_airv64.sh
"$PY" -m py_compile dataset/build_arc_eval_suite.py evaluate_checkpoint.py
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests/test_w1280_selected_airv64_launcher.py

if ! test -s "$DATA/eval_suite_manifest.json"; then
  staging="$DATA.building.$$"
  "$PY" dataset/build_arc_eval_suite.py \
    --arc2-challenges "$ARC2_C" --arc2-solutions "$ARC2_S" \
    --arc2-group-name arc2_holdout30 \
    --arc15-challenges "$ARC15_C" --arc15-solutions "$ARC15_S" \
    --arc15-group-name arc15_hard20 --arc15-task-limit 20 \
    --output-dir "$staging" --seed 20260810 --num-aug 64
  mv "$staging" "$DATA"
fi
"$PY" - "$DATA/eval_suite_manifest.json" <<'PY_DATA'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['num_aug']==64 and x['seed']==20260810
assert x['task_groups']['arc15_hard20']['tasks']==20
assert x['task_groups']['arc2_holdout30']['tasks']==30
assert sum(g['query_outputs'] for g in x['task_groups'].values())==70
PY_DATA

OUT="$RUN/eval_airv64"
if ! test -s "$OUT/step_830/metrics.json"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$CHECKPOINT" \
    --output-dir "$OUT" --step 830 global_batch_size=128 \
    "data_paths=[$DATA]" "data_paths_test=[$DATA]" eval_seed=20260810 \
    'evaluators.0.pass_Ks=[1,2,5,10,32,64]' \
    +evaluators.0.save_view_diagnostics=true
fi

"$PY" - "$PARENT" "$RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
parent,run=map(Path,sys.argv[1:]); rows=[]
for airv,path in (
 (8,parent/'formal/selected/airv8/step_830/metrics.json'),
 (32,parent/'formal/selected/airv32/step_830/metrics.json'),
 (64,run/'eval_airv64/step_830/metrics.json')):
 x=json.load(open(path))['metrics']; ks=(1,2,5,8) if airv==8 else ((1,2,5,10,32) if airv==32 else (1,2,5,10,32,64))
 rows.append({'airv':airv,'pass':{f'pass@{k}':float(x[f'ARC/pass@{k}']) for k in ks},
  'arc15_pass@2':float(x['ARC/arc15_hard20/pass@2']),
  'arc2_pass@2':float(x['ARC/arc2_holdout30/pass@2']),
  'cell_accuracy':float(x['all']['accuracy']),'shape_accuracy':float(x['all']['shape_accuracy']),
  'metrics_path':str(path)})
payload={'status':'complete','scope':'reduced dev50 only','checkpoint_step':830,
 'ttt_effective_examples_estimated':25400,'rows':rows}
(run/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY
rm -f "$RUN/BLOCKED"
touch "$RUN/W1280_SELECTED_AIRV64_COMPLETE"
echo "[$(date -Is)] W1280 selected reduced-dev50 AIRV-64 complete"
