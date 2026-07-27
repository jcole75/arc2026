#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"
SOURCE="$SOURCE_ROOT/step_300000"
TRAIN_DATA="${DRM_TRAIN_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug1000}"
EVAL_DATA="${DRM_EVAL_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug100}"
RUN_BASE="${DRM_RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
RUN="$RUN_BASE/drm_w2048_step300k_arc2_ttt_sweep_0_10_100_5k_10k_25k_lr6e5_airv100_b192_20260726"
TRAIN="$RUN/ttt_continuous"
EVALS="$RUN/evals"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_generalized_rl_arc2_100kex_eval
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-4}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED="${DRM_EVAL_SEED:-626262}"
TRAIN_SEED="${DRM_TTT_SWEEP_SEED:-605101}"

cd "$ROOT"
[[ -s "$SOURCE" && -s "$SOURCE_ROOT/all_config.yaml" && -s "$TRAIN_DATA/eval_suite_manifest.json" && -s "$EVAL_DATA/eval_suite_manifest.json" ]]
mkdir -p "$TRAIN" "$EVALS"
printf 'run_id=drm_w2048_step300k_arc2_ttt_step_sweep_lr6e5_airv100\nstarted_at=%s\nsource=%s\ntrain_data=%s\neval_data=%s\nsteps=0,10,100,5000,10000,25000\nbatch=%s\npeak_lr=6e-5\nwarmup_steps=2500\ntrain_seed=%s\neval_seed=%s\n' \
  "$(date -Is)" "$SOURCE" "$TRAIN_DATA" "$EVAL_DATA" "$TTT_BATCH" "$TRAIN_SEED" "$EVAL_SEED" | tee "$RUN/manifest.txt"

evaluate() {
  local checkpoint="$1" step="$2"
  local metrics="$EVALS/step_$step/metrics.json"
  [[ -s "$metrics" ]] && return
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_w2048_arc2_eval}" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$EVALS" --step "$step" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" "data_sampling_weights=null" \
      "eval_seed=$EVAL_SEED"
  [[ -s "$metrics" ]]
}

# Establish the true pretrained, zero-TTT baseline before adaptation.
evaluate "$SOURCE" 0

if [[ ! -s "$TRAIN/step_25000" || ! -s "$TRAIN/finetune_report.json" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" --checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$TRAIN" --adapt-epochs 25000 --max-steps 25000 \
      --log-every 100 --checkpoint-every 5000 --recovery-keep 2 \
      --ema-snapshot-steps 10 100 5000 10000 --wandb-mode disabled \
      "global_batch_size=$TTT_BATCH" "seed=$TRAIN_SEED" "lr=6e-5" \
      "lr_min_ratio=0.1" "lr_warmup_steps=2500"
fi

for step in 10 100 5000 10000 25000; do
  [[ -s "$TRAIN/step_$step" ]]
  evaluate "$TRAIN/step_$step" "$step"
done

"$PY" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for step in (0,10,100,5000,10000,25000):
 p=root/'evals'/f'step_{step}'/'metrics.json'; x=json.loads(p.read_text()); m=x['metrics']
 row={'ttt_steps':step,'examples_seen':step*4,'checkpoint':x['checkpoint'],'cell_accuracy':m['all']['accuracy']}
 for k in (1,2,5,10,100):
  row[f'pass@{k}']=m.get(f'ARC/arc2_holdout30/pass@{k}',m.get(f'ARC/pass@{k}'))
 rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
PY
