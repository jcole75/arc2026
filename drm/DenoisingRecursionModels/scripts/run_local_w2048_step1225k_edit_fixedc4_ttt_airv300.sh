#!/usr/bin/env bash
set -euo pipefail

# Repeat TTT on the step-1225000 edit+elastic pretrained checkpoint with
# fixed C=4 (no elastic schedule), then AIRV300.  Control results from the
# elastic-TTT head-to-head can be compared against this arm.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
PRETRAIN_STEP=1225000
SOURCE=/media/jcole75/8T/arc2026-models/drm/w2048_headtohead_from900k_20260801/edit_elastic/step_$PRETRAIN_STEP
DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step1225k_edit_fixedc4_ttt_adamatan2_airv300_20260804}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_edit_fixedc4_arc2_eval
# Matched example budget vs elastic TTT arm: 4167 * 12 ~= 50k.
TTT_STEPS=4167
TTT_BATCH=12
EVAL_BATCH=256

cd "$ROOT"
for path in "$PY" "$SOURCE" "$SOURCE.VALIDATED" "$DATA/eval_suite_manifest.json"; do
  [[ -s "$path" || -f "$path" ]]
done
mkdir -p "$RUN/checkpoints" "$RUN/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$SOURCE" "$PRETRAIN_STEP" <<'PY'
import hashlib, sys, torch
path, expected = sys.argv[1], int(sys.argv[2])
p = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
step = int(p.get('step', p.get('global_step', -1)))
assert step == expected, (step, expected)
digest = hashlib.sha256()
with open(path, 'rb') as handle:
    for chunk in iter(lambda: handle.read(8 << 20), b''):
        digest.update(chunk)
print(path, digest.hexdigest())
PY

printf '%s\n' \
  'arm=edit_elastic_pretrained_fixed_c4_ttt' \
  "pretraining_step=$PRETRAIN_STEP" \
  'pretrain_had_elastic_schedule=true' \
  'ttt_recurrence=fixed_C4' \
  'ttt_optimizer=adam_atan2' 'ttt_lr=0.00006_flat' \
  "ttt_steps=$TTT_STEPS" "ttt_batch=$TTT_BATCH" \
  "ttt_examples=$((TTT_STEPS * TTT_BATCH))" \
  'evaluation=AIRV300' \
  "started_at=$(date -Is)"

if [[ ! -s "$RUN/checkpoints/step_$TTT_STEPS" || ! -s "$RUN/checkpoints/finetune_report.json" ]]; then
  resume=()
  [[ -s "$RUN/checkpoints/latest_training_state.json" ]] && resume=(--resume)
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$RUN/checkpoints" \
      --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" --log-every 25 \
      --checkpoint-every 500 --recovery-keep 18 --ema-snapshot-steps "$TTT_STEPS" \
      "${resume[@]}" --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name "w2048-step1225k-edit-fixedc4-ttt-adamatan2-50kex" \
      --wandb-run-id w2048s1225keditfixedc4ttt50kex20260804 --ema-rate 0.9994 \
      "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
      lr_warmup_steps=667 ema=true optimizer=adam_atan2 \
      lr=6e-5 weight_decay=0.1 ++disable_compile=true
fi

METRICS="$RUN/eval_airv300/step_$TTT_STEPS/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_step1225k_edit_fixedc4_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$RUN/checkpoints/step_$TTT_STEPS" \
      --output-dir "$RUN/eval_airv300" --step "$TTT_STEPS" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$RUN" "$PRETRAIN_STEP" "$TTT_STEPS" "$TTT_BATCH" <<'PY'
import json, sys
from pathlib import Path
run, pretrain_step, ttt_step, batch = Path(sys.argv[1]), *map(int, sys.argv[2:])
m = json.loads((run / 'eval_airv300' / f'step_{ttt_step}' / 'metrics.json').read_text())['metrics']
row = {
    'arm': 'edit_elastic_pretrained_fixed_c4_ttt',
    'pretraining_step': pretrain_step,
    'ttt_recurrence': 'fixed_C4',
    'ttt_steps': ttt_step,
    'ttt_batch': batch,
    'ttt_examples': ttt_step * batch,
    'dense_accuracy': m['all']['accuracy'],
    'exact_accuracy': m['all']['exact_accuracy'],
    'lm_loss': m['all']['lm_loss'],
}
for k in (1, 2, 5, 10, 100, 300):
    row[f'pass@{k}'] = m.get(f'ARC/arc2_holdout30/pass@{k}', m.get(f'ARC/pass@{k}'))
(run / 'summary.json').write_text(json.dumps(row, indent=2) + '\n')
print(json.dumps(row, indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
