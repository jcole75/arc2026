#!/usr/bin/env bash
set -euo pipefail

STEP="${1:?usage: $0 PRETRAINING_STEP}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
MODEL_ROOT=/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801
SOURCE="$MODEL_ROOT/step_$STEP"
DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step${STEP}_adamatan2_50kex_airv300_20260802}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_STEPS=4167
TTT_BATCH=12
EVAL_BATCH=256

cd "$ROOT"
until [[ -s "$SOURCE" && -f "$SOURCE.VALIDATED" ]]; do sleep 15; done
[[ -s "$DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

printf '%s\n' \
  "pretraining_step=$STEP" 'arm=edit_elastic_anchored' \
  'ttt_steps=4167,batch=12,total_ttt_examples=50004' \
  'optimizer=adam_atan2,lr6e-5_flat,warmup667,weight_decay0.1' \
  'ema_rate=0.9994,evaluation=AIRV300' "started_at=$(date -Is)"

if [[ ! -s "$RUN/checkpoints/step_$TTT_STEPS" || ! -s "$RUN/checkpoints/finetune_report.json" ]]; then
  resume=()
  [[ -s "$RUN/checkpoints/latest_training_state.json" ]] && resume=(--resume)
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/checkpoints" \
      --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" --log-every 25 \
      --checkpoint-every 500 --recovery-keep 10 --ema-snapshot-steps "$TTT_STEPS" \
      "${resume[@]}" --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name "w2048-edit-elastic-step${STEP}-adamatan2-50kex" \
      --wandb-run-id "w2048editelastic${STEP}50kex20260802" --ema-rate 0.9994 \
      global_batch_size="$TTT_BATCH" seed=42 lr_min_ratio=1.0 lr_warmup_steps=667 \
      ema=true optimizer=adam_atan2 lr=6e-5 weight_decay=0.1 ++disable_compile=true
fi

METRICS="$RUN/eval_airv300/step_$TTT_STEPS/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_edit_elastic50k_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$RUN/checkpoints/step_$TTT_STEPS" \
      --output-dir "$RUN/eval_airv300" --step "$TTT_STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$RUN" "$STEP" "$TTT_STEPS" "$TTT_BATCH" <<'PY'
import json, sys
from pathlib import Path
run, pretrain_step, ttt_step, batch = Path(sys.argv[1]), *map(int, sys.argv[2:])
m = json.loads((run/'eval_airv300'/f'step_{ttt_step}'/'metrics.json').read_text())['metrics']
row = {'arm':'edit_elastic','pretraining_step':pretrain_step,'ttt_steps':ttt_step,
       'ttt_batch':batch,'ttt_examples':ttt_step*batch,
       'dense_accuracy':m['all']['accuracy'],'exact_accuracy':m['all']['exact_accuracy'],
       'lm_loss':m['all']['lm_loss']}
for k in (1,2,5,10,100,300):
    row[f'pass@{k}'] = m.get(f'ARC/arc2_holdout30/pass@{k}',m.get(f'ARC/pass@{k}'))
(run/'summary.json').write_text(json.dumps(row,indent=2)+'\n')
print(json.dumps(row,indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
