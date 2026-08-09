#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_850000"
DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
CONTROL_STATE="/media/jcole75/8T/arc2026-runs/drm_w2048_step850k_adamatan2_ttt5k_airv300_20260801/checkpoints/training_state_step_5000.pt"
COMBINED_STATE="/media/jcole75/8T/arc2026-runs/drm_w2048_step850k_combined_adamatan2_100kex_airv300_20260801/checkpoints/training_state_step_7506.pt"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step850k_plus40kex_airv300_20260801}"
CONTROL_CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval"
COMBINED_CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_attack_weight001_arc2_eval"
EVAL_BATCH=256

cd "$ROOT"
for path in "$PY" "$SOURCE" "$CONTROL_STATE" "$COMBINED_STATE" "$DATA/eval_suite_manifest.json"; do
  [[ -s "$path" ]]
done
mkdir -p "$RUN/control/checkpoints" "$RUN/control/eval_airv300" \
  "$RUN/combined/checkpoints" "$RUN/combined/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

printf '%s\n' \
  'source_checkpoint_step=850000' \
  'continuation_examples_per_arm=40000' \
  'control=5000_to7000,batch20,total_examples140000' \
  'combined=replay7506_to8334_then_continue_to11668,batch12,total_examples140016' \
  'optimizer=adam_atan2,lr6e-5_flat,weight_decay0.1' \
  'evaluation=EMA,AIRV300' "started_at=$(date -Is)"

train_control() {
  local out="$RUN/control/checkpoints"
  [[ -s "$out/step_7000" && -s "$out/finetune_report.json" ]] && return
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONTROL_CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$out" \
      --adapt-epochs 7000 --max-steps 7000 --resume-from "$CONTROL_STATE" \
      --log-every 25 --checkpoint-every 500 --recovery-keep 6 \
      --ema-snapshot-steps 7000 --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step850k-control-adamatan2-100k-to140kex \
      --wandb-run-id w2048s850kcontrol140kex20260801 --ema-rate 0.999 \
      global_batch_size=20 seed=42 lr_min_ratio=1.0 lr_warmup_steps=400 \
      ema=true optimizer=adam_atan2 lr=6e-5 weight_decay=0.1
}

train_combined() {
  local out="$RUN/combined/checkpoints"
  [[ -s "$out/step_11668" && -s "$out/finetune_report.json" ]] && return
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$COMBINED_CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$out" \
      --adapt-epochs 11668 --max-steps 11668 --resume-from "$COMBINED_STATE" \
      --log-every 25 --checkpoint-every 834 --recovery-keep 7 \
      --ema-snapshot-steps 11668 --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step850k-combined-adamatan2-100k-to140kex \
      --wandb-run-id w2048s850kcombined140kex20260801 --ema-rate 0.9994 \
      global_batch_size=12 seed=42 lr_min_ratio=1.0 lr_warmup_steps=667 \
      ema=true optimizer=adam_atan2 lr=6e-5 weight_decay=0.1 \
      arch.adversarial_assistant_warmup_steps=417 \
      arch.training_recurrent_weight_noise_warmup_steps=167 \
      arch.training_recurrent_weight_noise_anneal_start_step=5000 \
      arch.training_recurrent_weight_noise_anneal_end_step=6667 \
      ++disable_compile=true
}

evaluate_arm() {
  local arm="$1" config="$2" step="$3"
  local checkpoint="$RUN/$arm/checkpoints/step_$step"
  local output="$RUN/$arm/eval_airv300"
  local metrics="$output/step_$step/metrics.json"
  [[ -s "$metrics" ]] && return
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_plus40kex_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$config" \
      --checkpoint "$checkpoint" --output-dir "$output" --step "$step" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
  [[ -s "$metrics" ]]
}

train_control
evaluate_arm control "$CONTROL_CONFIG" 7000
train_combined
evaluate_arm combined "$COMBINED_CONFIG" 11668

"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm,step,batch,total_examples in (
    ('control',7000,20,140000),('combined',11668,12,140016)
):
    m=json.loads((root/arm/'eval_airv300'/f'step_{step}'/'metrics.json').read_text())['metrics']
    row={'arm':arm,'ttt_step':step,'batch':batch,'total_ttt_examples':total_examples,
         'dense_accuracy':m['all']['accuracy'],'exact_accuracy':m['all']['exact_accuracy'],
         'lm_loss':m['all']['lm_loss']}
    for k in (1,2,5,10,100,300):
        row[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}',m.get(f'ARC/pass@{k}'))
    rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
