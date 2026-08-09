#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE=/media/jcole75/8T/arc2026-models/drm/w2048_headtohead_from900k_20260801/edit_elastic/step_925000
DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300
PRIOR=/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step925k_adamatan2_airv300_20260801
STATE="$PRIOR/edit_elastic/checkpoints/training_state_step_4000.pt"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step925k_edit_elastic_100kex_airv300_20260802}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TARGET_STEPS=8334
BATCH=12
EVAL_BATCH=256

cd "$ROOT"
for path in "$PY" "$SOURCE" "$STATE" "$DATA/eval_suite_manifest.json"; do
  [[ -s "$path" ]]
done
mkdir -p "$RUN/checkpoints" "$RUN/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

printf '%s\n' \
  'arm=pretrained_edit_elastic_anchored' \
  'pretraining_checkpoint_step=925000' \
  'continuation_source_ttt_step=4000' \
  'prior_evaluated_ttt_step=4167' \
  'target_ttt_step=8334' \
  'batch=12,total_ttt_examples=100008' \
  'optimizer=adam_atan2,lr6e-5_flat,warmup667,weight_decay0.1' \
  'ema_rate=0.9994,evaluation=AIRV300' \
  "started_at=$(date -Is)"

if [[ ! -s "$RUN/checkpoints/step_$TARGET_STEPS" || ! -s "$RUN/checkpoints/finetune_report.json" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/checkpoints" \
      --adapt-epochs "$TARGET_STEPS" --max-steps "$TARGET_STEPS" \
      --resume-from "$STATE" --log-every 25 --checkpoint-every 500 \
      --recovery-keep 10 --ema-snapshot-steps "$TARGET_STEPS" \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step925k-edit-elastic-adamatan2-50k-to100kex \
      --wandb-run-id w2048s925keditelastic100kex20260802 --ema-rate 0.9994 \
      global_batch_size="$BATCH" seed=42 lr_min_ratio=1.0 lr_warmup_steps=667 \
      ema=true optimizer=adam_atan2 lr=6e-5 weight_decay=0.1 ++disable_compile=true
fi

METRICS="$RUN/eval_airv300/step_$TARGET_STEPS/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_edit_elastic100k_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$RUN/checkpoints/step_$TARGET_STEPS" \
      --output-dir "$RUN/eval_airv300" --step "$TARGET_STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$PRIOR" "$RUN" "$TARGET_STEPS" "$BATCH" <<'PY'
import json, sys
from pathlib import Path

prior, run, step, batch = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
baseline = next(row for row in json.loads((prior / 'summary.json').read_text()) if row['arm'] == 'edit_elastic')
m = json.loads((run / 'eval_airv300' / f'step_{step}' / 'metrics.json').read_text())['metrics']
row = {
    'arm': 'edit_elastic', 'pretraining_step': 925000, 'ttt_steps': step,
    'ttt_batch': batch, 'ttt_examples': step * batch,
    'dense_accuracy': m['all']['accuracy'], 'exact_accuracy': m['all']['exact_accuracy'],
    'lm_loss': m['all']['lm_loss'],
}
for k in (1, 2, 5, 10, 100, 300):
    row[f'pass@{k}'] = m.get(f'ARC/arc2_holdout30/pass@{k}', m.get(f'ARC/pass@{k}'))
summary = {'baseline_50k_examples': baseline, 'continued_100k_examples': row}
(run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
