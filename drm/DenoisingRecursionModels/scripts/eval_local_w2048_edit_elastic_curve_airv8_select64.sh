#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
RUN="${DRM_TTT_RUN:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1150000_ttt_curve_airv64_20260803}"
BASE="${DRM_TTT_SUITE_BASE:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
CONFIG="${DRM_TTT_CONFIG:-cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval}"
cd "$ROOT"
for step in 500 1000 1500 2000; do [[ -e "$RUN/checkpoints/step_$step" ]]; done
mkdir -p "$RUN/evals_airv8" "$RUN/eval_airv64_selected"
for step in 500 1000 1500 2000; do
  out="$RUN/evals_airv8"; m="$out/step_$step/metrics.json"
  if [[ ! -s "$m" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_$step" \
      --output-dir "$out" --step "$step" global_batch_size=128 \
      "data_paths=[$BASE/aug8]" "data_paths_test=[$BASE/aug8]" eval_seed=20260803 \
      evaluators.0.pass_Ks='[1,2,5,8]'
  fi
done
"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]); rows=[]
for s in (500,1000,1500,2000):
 m=json.loads((r/'evals_airv8'/f'step_{s}'/'metrics.json').read_text())['metrics']
 rows.append({'ttt_steps':s,'ttt_examples':s*12,'pass@1':m.get('ARC/arc2_holdout30/pass@1'),'pass@2':m.get('ARC/arc2_holdout30/pass@2'),'pass@8':m.get('ARC/arc2_holdout30/pass@8'),'dense_accuracy':m['all']['accuracy'],'exact_accuracy':m['all']['exact_accuracy'],'lm_loss':m['all']['lm_loss']})
w=max(rows,key=lambda x:(x['pass@2'],x['pass@1'],x['pass@8'],x['dense_accuracy']))
(r/'airv8_selection.json').write_text(json.dumps({'rows':rows,'winner':w},indent=2)+'\n')
print(json.dumps({'rows':rows,'winner':w},indent=2))
PY
winner=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["ttt_steps"])' "$RUN/airv8_selection.json")
out="$RUN/eval_airv64_selected"; m="$out/step_$winner/metrics.json"
if [[ ! -s "$m" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_$winner" \
    --output-dir "$out" --step "$winner" global_batch_size=128 \
    "data_paths=[$BASE/aug64]" "data_paths_test=[$BASE/aug64]" eval_seed=20260803 \
    evaluators.0.pass_Ks='[1,2,5,10,64]'
fi
touch "$RUN/AIRV8_SELECT_AIRV64_COMPLETE"
