#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_500000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug1000"
EVAL_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug100"
RUN="/media/jcole75/8T/arc2026-runs/drm_w2048_step500k_arc2_ttt5k_b20_flat6e5_airv100_b192_20260728"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_generalized_rl_arc2_100kex_eval"

cd "$ROOT"
[[ -x "$PY" ]]
[[ -s "$SOURCE" ]]
[[ -s "$TRAIN_DATA/eval_suite_manifest.json" ]]
[[ -s "$EVAL_DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/evals"
exec > >(tee -a "$RUN/run.log") 2>&1

printf 'source=%s\n' "$SOURCE"
printf 'source_sha256=%s\n' "$(sha256sum "$SOURCE" | awk '{print $1}')"
printf 'train_data=%s\n' "$TRAIN_DATA"
printf 'eval_data=%s\n' "$EVAL_DATA"
printf 'lr=6e-5\nsteps=2000,5000\nexamples=40000,100000\n'
printf 'warmup_steps=400\nttt_batch=20\neval_batch=192\nairv=100\n'
printf 'train_seed=605301\neval_seed=626262\nstarted_at=%s\n' "$(date -Is)"

if [[ ! -s "$RUN/checkpoints/flat6e5/step_5000" || ! -s "$RUN/checkpoints/flat6e5/finetune_report.json" ]]; then
  mkdir -p "$RUN/checkpoints/flat6e5"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN/checkpoints/flat6e5" --adapt-epochs 5000 --max-steps 5000 \
      --log-every 50 --checkpoint-every 1000 --recovery-keep 1 \
      --ema-snapshot-steps 2000 --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step500k-arc2-ttt5k-b20-flat6e5 \
      global_batch_size=20 seed=605301 lr=6e-5 lr_min_ratio=1.0 lr_warmup_steps=400
fi

for step in 2000 5000; do
  metrics="$RUN/evals/flat6e5/step_$step/metrics.json"
  if [[ ! -s "$metrics" ]]; then
    mkdir -p "$RUN/evals/flat6e5"
    env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
      TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_step500k_eval \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN/checkpoints/flat6e5/step_$step" \
        --output-dir "$RUN/evals/flat6e5" --step "$step" \
        global_batch_size=192 "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
        data_sampling_weights=null eval_seed=626262
  fi
done

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
