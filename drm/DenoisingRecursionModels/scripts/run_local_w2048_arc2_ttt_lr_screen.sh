#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"
SOURCE="$SOURCE_ROOT/step_300000"
TRAIN_DATA="${DRM_TRAIN_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug1000}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug20}"
RUN_BASE="${DRM_RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN="$RUN_BASE/drm_w2048_step300k_arc2_ttt500_lr_screen_airv20_b192_20260726"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_generalized_rl_arc2_100kex_eval
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-4}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED="${DRM_EVAL_SEED:-626262}"
TRAIN_SEED="${DRM_TTT_LR_SCREEN_SEED:-605201}"

cd "$ROOT"
[[ -s "$SOURCE" && -s "$TRAIN_DATA/eval_suite_manifest.json" && -s "$EVAL_DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/evals"
printf 'run_id=drm_w2048_step300k_arc2_ttt500_lr_screen\nstarted_at=%s\nsource=%s\ntrain_data=%s\neval_data=%s\nlrs=3e-6,1e-5,3e-5,6e-5\nsteps=500\nbatch=%s\nwarmup_steps=50\ntrain_seed=%s\neval_seed=%s\n' \
  "$(date -Is)" "$SOURCE" "$TRAIN_DATA" "$EVAL_DATA" "$TTT_BATCH" "$TRAIN_SEED" "$EVAL_SEED" | tee "$RUN/manifest.txt"

evaluate() {
  local checkpoint="$1" label="$2" step="$3"
  local output="$RUN/evals/$label" metrics="$RUN/evals/$label/step_$step/metrics.json"
  [[ -s "$metrics" ]] && return
  mkdir -p "$output"
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_w2048_arc2_eval}" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$output" --step "$step" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" "data_sampling_weights=null" \
      "eval_seed=$EVAL_SEED"
}

train_arm() {
  local label="$1" lr="$2"
  local output="$RUN/checkpoints/$label"
  if [[ ! -s "$output/step_500" || ! -s "$output/finetune_report.json" ]]; then
    mkdir -p "$output"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" --checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$output" --adapt-epochs 500 --max-steps 500 \
        --log-every 100 --checkpoint-every 500 --recovery-keep 1 --wandb-mode disabled \
        "global_batch_size=$TTT_BATCH" "seed=$TRAIN_SEED" "lr=$lr" \
        "lr_min_ratio=0.1" "lr_warmup_steps=50"
  fi
  evaluate "$output/step_500" "$label" 500
}

# Shared pretrained baseline, followed by seed- and data-matched LR arms.
evaluate "$SOURCE" zero_shot 0
train_arm lr3e6 3e-6
train_arm lr1e5 1e-5
train_arm lr3e5 3e-5
train_arm lr6e5 6e-5

"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for label,lr,step in (('zero_shot',0.0,0),('lr3e6',3e-6,500),('lr1e5',1e-5,500),('lr3e5',3e-5,500),('lr6e5',6e-5,500)):
 p=root/'evals'/label/f'step_{step}'/'metrics.json'; x=json.loads(p.read_text()); m=x['metrics']
 row={'label':label,'lr':lr,'ttt_steps':step,'examples_seen':step*4,'cell_accuracy':m['all']['accuracy']}
 for k in (1,2,5,10,100):
  row[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}',m.get(f'ARC/pass@{k}'))
 rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY
