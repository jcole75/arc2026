#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug32
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_airv32_eval
EVAL_BATCH=128
STEPS=(1000 2000 3000 4167)

cd "$ROOT"
[[ -s "$DATA/eval_suite_manifest.json" ]]
for step in "${STEPS[@]}"; do
  [[ -s "$RUN/checkpoints/training_state_step_$step.pt" || -s "$RUN/checkpoints/step_$step" ]]
done
"$PY" scripts/materialize_ttt_ema_snapshots.py \
  --checkpoint-dir "$RUN/checkpoints" --steps 1000 2000 3000 --ema-rate 0.9994
mkdir -p "$RUN/eval_airv32"
exec > >(tee -a "$RUN/curve_airv32.log") 2>&1

printf '%s\n' \
  'arm=edit_elastic_anchored' 'pretraining_step=1025000' \
  'ttt_batch=12' 'ttt_examples=steps*12' 'evaluation=AIRV32' \
  "started_at=$(date -Is)"

for step in "${STEPS[@]}"; do
  output="$RUN/eval_airv32"
  metrics="$output/step_$step/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$output"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN/checkpoints/step_$step" --output-dir "$output" \
        --step "$step" "global_batch_size=$EVAL_BATCH" \
        "data_paths=[$DATA]" "data_paths_test=[$DATA]" eval_seed=4242
  fi
  [[ -s "$metrics" ]]
done

"$PY" - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for step in (1000, 2000, 3000, 4167):
    m = json.loads((root/'eval_airv32'/f'step_{step}'/'metrics.json').read_text())['metrics']
    row = {'pretraining_step': 1025000, 'ttt_steps': step, 'ttt_batch': 12,
           'ttt_examples': step*12, 'dense_accuracy': m['all']['accuracy'],
           'exact_accuracy': m['all']['exact_accuracy'], 'lm_loss': m['all']['lm_loss']}
    for k in (1,2,5,10,32):
        row[f'pass@{k}'] = m.get(f'ARC/arc2_holdout30/pass@{k}', m.get(f'ARC/pass@{k}'))
    rows.append(row)
def rank(row):
    return (row['pass@2'], row['pass@1'], row['pass@32'], row['dense_accuracy'], -row['lm_loss'])
winner = max(rows, key=rank)
(root/'curve_airv32_summary.json').write_text(json.dumps({'rows':rows,'winner':winner}, indent=2)+'\n')
print(json.dumps({'rows':rows,'winner':winner}, indent=2))
PY
touch "$RUN/CURVE_AIRV32_COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
