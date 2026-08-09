#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
MODEL_ROOT=/media/jcole75/8T/arc2026-models/drm/w2048_headtohead_from900k_20260801
CONTROL_SOURCE="$MODEL_ROOT/control/step_925000"
EDIT_SOURCE="$MODEL_ROOT/edit_elastic/step_925000"
DATA=/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step925k_adamatan2_airv300_20260801}"
CONTROL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval
EDIT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH=256

cd "$ROOT"
for marker in "$MODEL_ROOT/control/VALIDATED" "$MODEL_ROOT/edit_elastic/VALIDATED"; do
  [[ -f "$marker" ]]
done
for path in "$PY" "$CONTROL_SOURCE" "$EDIT_SOURCE" "$DATA/eval_suite_manifest.json"; do
  [[ -s "$path" ]]
done
mkdir -p "$RUN/control/checkpoints" "$RUN/control/eval_airv300" \
  "$RUN/edit_elastic/checkpoints" "$RUN/edit_elastic/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$CONTROL_SOURCE" "$EDIT_SOURCE" <<'PY'
import hashlib,sys,torch
for path in sys.argv[1:]:
    p=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    assert int(p.get('step',p.get('global_step',-1)))==925000
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20),b''):
            digest.update(chunk)
    print(path,digest.hexdigest())
PY

printf '%s\n' \
  'comparison=fixed_c4_control_vs_pretrained_edit_elastic_anchored' \
  'common_parent_step=900000' 'comparison_checkpoint_step=925000' \
  'pretraining_increment_steps=25000' 'pretraining_batch=64' \
  'ttt_optimizer=adam_atan2' 'ttt_lr=0.00006_flat' \
  'ttt_examples_per_arm=50000' 'evaluation=AIRV300' \
  "started_at=$(date -Is)"

train_arm() {
  local arm="$1" config="$2" source="$3" steps="$4" batch="$5" warmup="$6" ema="$7" run_id="$8"
  local out="$RUN/$arm/checkpoints"
  [[ -s "$out/step_$steps" && -s "$out/finetune_report.json" ]] && return
  resume=()
  [[ -s "$out/latest_training_state.json" ]] && resume=(--resume)
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$config" \
      --checkpoint "$source" --data-path "$DATA" --output-dir "$out" \
      --adapt-epochs "$steps" --max-steps "$steps" --log-every 25 \
      --checkpoint-every 500 --recovery-keep 18 --ema-snapshot-steps "$steps" \
      "${resume[@]}" --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name "w2048-step925k-${arm}-adam-atan2-50kex" \
      --wandb-run-id "$run_id" --ema-rate "$ema" \
      "global_batch_size=$batch" seed=42 lr_min_ratio=1.0 \
      "lr_warmup_steps=$warmup" ema=true optimizer=adam_atan2 \
      lr=6e-5 weight_decay=0.1 ++disable_compile=true
}

evaluate_arm() {
  local arm="$1" config="$2" step="$3"
  local output="$RUN/$arm/eval_airv300"
  local metrics="$output/step_$step/metrics.json"
  [[ -s "$metrics" ]] && return
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_headtohead925k_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$config" \
      --checkpoint "$RUN/$arm/checkpoints/step_$step" \
      --output-dir "$output" --step "$step" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
  [[ -s "$metrics" ]]
}

# Evaluate the new pretrained treatment first, then its exact control.
train_arm edit_elastic "$EDIT_CONFIG" "$EDIT_SOURCE" 4167 12 667 0.9994 \
  w2048s925keditelastic50kex20260801
evaluate_arm edit_elastic "$EDIT_CONFIG" 4167
train_arm control "$CONTROL_CONFIG" "$CONTROL_SOURCE" 2500 20 400 0.999 \
  w2048s925kcontrol50kex20260801
evaluate_arm control "$CONTROL_CONFIG" 2500

"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm,step,batch,config in (
    ('edit_elastic',4167,12,'combined'),('control',2500,20,'fixed_c4')
):
    m=json.loads((root/arm/'eval_airv300'/f'step_{step}'/'metrics.json').read_text())['metrics']
    row={'arm':arm,'config':config,'pretraining_step':925000,'ttt_steps':step,
         'ttt_batch':batch,'ttt_examples':step*batch,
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
