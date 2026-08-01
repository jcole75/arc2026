#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_850000}"
DATA="${DRM_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step850k_combined_adamatan2_100kex_airv300_20260801}"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_attack_weight001_arc2_eval"
TTT_STEPS=8334
TTT_BATCH=12
EVAL_BATCH=256
EMA_RATE=0.9994

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" && -s "$DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/eval_airv300"
exec > >(tee -a "$RUN/run.log") 2>&1

"$PY" - "$SOURCE" "$DATA" <<'PY'
import hashlib,json,sys
from pathlib import Path
source,data=map(Path,sys.argv[1:])
manifest=json.loads((data/'eval_suite_manifest.json').read_text())
assert manifest['version']=='drm-arc2-checkpoint-eval-suite-v1'
assert manifest['seed']==42 and manifest['num_aug']==300
assert manifest['task_groups']['arc2_holdout30']['tasks']==30
print(f"[protocol] source_sha256={hashlib.sha256(source.read_bytes()).hexdigest()}")
PY

printf '%s\n' \
  'checkpoint_step=850000' \
  'treatment=elastic_c2_c6+observed_only_neutral_edit+attack_only_aar+recurrent_weight_noise_0.001' \
  'optimizer=adam_atan2' 'lr=0.00006' 'lr_schedule=flat' \
  'lr_warmup_steps=667' "ema=$EMA_RATE" 'weight_decay=0.1' \
  "ttt_steps=$TTT_STEPS" "ttt_batch=$TTT_BATCH" \
  "ttt_examples=$((TTT_STEPS * TTT_BATCH))" \
  'protocol_deviation=batch16_oom_batch12_selected; steps_and_step_schedules_scaled_from_batch20' \
  'airv_candidates=300' "eval_batch=$EVAL_BATCH" \
  "started_at=$(date -Is)"

ADAPT="$RUN/checkpoints"
if [[ ! -s "$ADAPT/step_$TTT_STEPS" || ! -s "$ADAPT/finetune_report.json" ]]; then
  resume=()
  [[ -s "$ADAPT/latest_training_state.json" ]] && resume=(--resume)
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$ADAPT" \
      --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" --log-every 25 \
      --checkpoint-every 834 --recovery-keep 12 \
      --ema-snapshot-steps "$TTT_STEPS" "${resume[@]}" \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step850k-combined-adam-atan2-flat6e5-100kex \
      --wandb-run-id w2048s850kcombinedadam100kex20260801 \
      --ema-rate "$EMA_RATE" "global_batch_size=$TTT_BATCH" seed=42 \
      lr_min_ratio=1.0 lr_warmup_steps=667 ema=true \
      optimizer=adam_atan2 lr=6e-5 weight_decay=0.1 \
      arch.adversarial_assistant_warmup_steps=417 \
      arch.training_recurrent_weight_noise_warmup_steps=167 \
      arch.training_recurrent_weight_noise_anneal_start_step=5000 \
      arch.training_recurrent_weight_noise_anneal_end_step=6667 \
      ++disable_compile=true
fi
[[ -s "$ADAPT/step_$TTT_STEPS" ]]

METRICS="$RUN/eval_airv300/step_$TTT_STEPS/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_combined_airv300 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$ADAPT/step_$TTT_STEPS" \
      --output-dir "$RUN/eval_airv300" --step "$TTT_STEPS" \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$METRICS" "$RUN/summary.json" <<'PY'
import json,sys
from pathlib import Path
m=json.loads(Path(sys.argv[1]).read_text())['metrics']
s={
 'checkpoint_step':850000,'treatment':'combined','optimizer':'adam_atan2',
 'ttt_steps':8334,'ttt_batch':12,'ttt_examples':100008,
 'dense_accuracy':m['all']['accuracy'],'exact_accuracy':m['all']['exact_accuracy'],
 'lm_loss':m['all']['lm_loss'],
}
for k in (1,2,5,10,100,300):
 s[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}',m.get(f'ARC/pass@{k}'))
Path(sys.argv[2]).write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(s,indent=2))
PY
touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
