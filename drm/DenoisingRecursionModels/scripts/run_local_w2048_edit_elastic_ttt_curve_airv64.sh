#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_TTT_SOURCE:-/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1150000}"
TRAIN_DATA="${DRM_TTT_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
EVAL_DATA="${DRM_TTT_EVAL_DATA:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug64}"
RUN="${DRM_TTT_RUN:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1150000_ttt_curve_airv64_20260803}"
CONFIG="${DRM_TTT_CONFIG:-cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval}"
STEPS=(500 1000 1500 2000)

cd "$ROOT"
for path in "$PY" "$SOURCE" "$SOURCE.VALIDATED" "$TRAIN_DATA" "$EVAL_DATA/eval_suite_manifest.json"; do [[ -e "$path" ]]; done
mkdir -p "$RUN/checkpoints" "$RUN/evals"
exec > >(tee -a "$RUN/run.log") 2>&1

if [[ ! -s "$RUN/checkpoints/training_state_step_2000.pt" && ! -s "$RUN/checkpoints/step_2000" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN/checkpoints" --adapt-epochs 2000 --max-steps 2000 \
      --log-every 25 --checkpoint-every 500 --recovery-keep 7 \
      --ema-snapshot-steps 500 1000 1500 2000 --wandb-mode online \
      --wandb-project arc2026-drm --wandb-run-name w2048-edit-elastic-step1150000-adamatan2-curve2k \
      --wandb-run-id w2048editelastic1150kcurve2k20260803 --ema-rate 0.9994 \
      global_batch_size=12 seed=42 lr_min_ratio=1.0 lr_warmup_steps=667 \
      ema=true optimizer=adam_atan2 lr=6e-5 weight_decay=0.1 ++disable_compile=true
fi

if [[ "${DRM_SKIP_EVAL:-0}" == 1 ]]; then
  printf 'training_complete_without_eval=%s\n' "$(date -Is)"
  exit 0
fi

"$PY" scripts/materialize_ttt_ema_snapshots.py --checkpoint-dir "$RUN/checkpoints" \
  --steps 500 1000 1500 --ema-rate 0.9994

for step in "${STEPS[@]}"; do
  output="$RUN/evals/curve"
  metrics="$output/step_$step/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$output"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN/checkpoints/step_$step" --output-dir "$output" --step "$step" \
        global_batch_size=128 "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
        eval_seed=20260803 evaluators.0.pass_Ks='[1,2,5,10,64]'
  fi
done

"$PY" - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); rows=[]
for step in (500,1000,1500,2000):
    m=json.loads((root/'evals'/'curve'/f'step_{step}'/'metrics.json').read_text())['metrics']
    row={'ttt_steps':step,'ttt_batch':12,'ttt_examples':step*12,
         'dense_accuracy':m['all']['accuracy'],'exact_accuracy':m['all']['exact_accuracy'],'lm_loss':m['all']['lm_loss']}
    for k in (1,2,5,10,64): row[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}', m.get(f'ARC/pass@{k}'))
    rows.append(row)
(root/'summary.json').write_text(json.dumps({'pretraining_step':1150000,'airv_count':64,'rows':rows},indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
