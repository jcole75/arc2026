#!/usr/bin/env bash
set -euo pipefail

# Fixed C=4 TTT (no elastic schedule) on the edit+elastic pretrained
# step_1225000 checkpoint, then AIRV-64 eval.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
PRETRAIN_STEP=1225000
SOURCE=/media/jcole75/8T/arc2026-models/drm/w2048_headtohead_from900k_20260801/edit_elastic/step_$PRETRAIN_STEP
TRAIN_DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300
EVAL_DATA=/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug64
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step1225k_edit_fixedc4_ttt_adamatan2_airv64_20260804}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_edit_fixedc4_arc2_eval
TTT_STEPS=4167
TTT_BATCH=12
EVAL_BATCH=128
EVAL_SEED=20260803

cd "$ROOT"
for path in "$PY" "$SOURCE" "$SOURCE.VALIDATED" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json"
do
  [[ -s "$path" || -f "$path" ]]
done
mkdir -p "$RUN/checkpoints" "$RUN/eval_airv64"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$SOURCE" "$PRETRAIN_STEP" "$EVAL_DATA" <<'PY'
import hashlib, json, sys, torch
from pathlib import Path
path, expected = sys.argv[1], int(sys.argv[2])
p = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
step = int(p.get('step', p.get('global_step', -1)))
assert step == expected, (step, expected)
digest = hashlib.sha256()
with open(path, 'rb') as handle:
    for chunk in iter(lambda: handle.read(8 << 20), b''):
        digest.update(chunk)
print(path, digest.hexdigest())
manifest = json.loads(Path(sys.argv[3], 'eval_suite_manifest.json').read_text())
assert int(manifest['num_aug']) == 64
print('eval_suite_seed', manifest['seed'], 'num_aug', manifest['num_aug'])
PY

printf '%s\n' \
  'arm=edit_elastic_pretrained_fixed_c4_ttt' \
  "pretraining_step=$PRETRAIN_STEP" \
  'pretrain_had_elastic_schedule=true' \
  'ttt_recurrence=fixed_C4' \
  'ttt_optimizer=adam_atan2' 'ttt_lr=0.00006_flat' \
  "ttt_steps=$TTT_STEPS" "ttt_batch=$TTT_BATCH" \
  "ttt_examples=$((TTT_STEPS * TTT_BATCH))" \
  'evaluation=AIRV64' "eval_suite=$EVAL_DATA" "eval_seed=$EVAL_SEED" \
  "started_at=$(date -Is)"

if [[ ! -s "$RUN/checkpoints/step_$TTT_STEPS" || ! -s "$RUN/checkpoints/finetune_report.json" ]]; then
  resume=()
  [[ -s "$RUN/checkpoints/latest_training_state.json" ]] && resume=(--resume)
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" --output-dir "$RUN/checkpoints" \
      --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" --log-every 25 \
      --checkpoint-every 500 --recovery-keep 18 --ema-snapshot-steps "$TTT_STEPS" \
      "${resume[@]}" --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name "w2048-step1225k-edit-fixedc4-ttt-adamatan2-50kex-airv64" \
      --wandb-run-id w2048s1225keditfixedc4ttt50kexairv6420260804 --ema-rate 0.9994 \
      "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
      lr_warmup_steps=667 ema=true optimizer=adam_atan2 \
      lr=6e-5 weight_decay=0.1 ++disable_compile=true
fi

METRICS="$RUN/eval_airv64/step_$TTT_STEPS/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_step1225k_edit_fixedc4_airv64 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$RUN/checkpoints/step_$TTT_STEPS" \
      --output-dir "$RUN/eval_airv64" --step "$TTT_STEPS" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" "eval_seed=$EVAL_SEED" \
      "evaluators.0.pass_Ks=[1,2,5,10,64]"
fi
[[ -s "$METRICS" ]]

"$PY" - "$RUN" "$PRETRAIN_STEP" "$TTT_STEPS" "$TTT_BATCH" <<'PY'
import json, sys
from pathlib import Path
run, pretrain_step, ttt_step, batch = Path(sys.argv[1]), *map(int, sys.argv[2:])
m = json.loads((run / 'eval_airv64' / f'step_{ttt_step}' / 'metrics.json').read_text())['metrics']
row = {
    'arm': 'edit_elastic_pretrained_fixed_c4_ttt',
    'pretraining_step': pretrain_step,
    'ttt_recurrence': 'fixed_C4',
    'ttt_steps': ttt_step,
    'ttt_batch': batch,
    'ttt_examples': ttt_step * batch,
    'airv_count': 64,
    'dense_accuracy': m['all']['accuracy'],
    'exact_accuracy': m['all']['exact_accuracy'],
    'lm_loss': m['all']['lm_loss'],
}
for k in (1, 2, 5, 10, 64):
    row[f'pass@{k}'] = m.get(f'ARC/arc2_holdout30/pass@{k}', m.get(f'ARC/pass@{k}'))
(run / 'summary.json').write_text(json.dumps(row, indent=2) + '\n')
print(json.dumps(row, indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
