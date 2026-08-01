#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_575000}"
DATA="${DRM_ARC2_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step575k_muon5k_airv300_20260729}"
CHECKPOINT_STEP="${DRM_CHECKPOINT_STEP:-575000}"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_lr1e4_flat_eval"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
SELECTED_BATCH_FILE="$RUN/batch_probe/selected_batch.txt"

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" && -s "$DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints" "$RUN/evals" "$RUN/batch_probe"
exec > >(tee -a "$RUN/run.log") 2>&1

printf 'source=%s\nsource_sha256=%s\ndata=%s\n' \
  "$SOURCE" "$(sha256sum "$SOURCE" | awk '{print $1}')" "$DATA"
printf 'optimizer=muon\nsteps=5000\nhidden_lr=0.0025\naux_adam_lr=0.0003\n'
printf 'momentum=0.95\nweight_decay=0.05\nema=0.99\nwarmup_steps=25\n'
printf 'eval_batch=%s\nairv_views=300\nstarted_at=%s\n' "$EVAL_BATCH" "$(date -Is)"

probe_batch() {
  local batch="$1"
  local out="$RUN/batch_probe/batch_$batch"
  local log="$RUN/batch_probe/batch_$batch.log"
  rm -rf "$out"
  mkdir -p "$out"
  printf '[probe] testing batch=%s for exactly 20 Muon updates\n' "$batch"
  if env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$out" \
        --adapt-epochs 20 --max-steps 20 --log-every 5 \
        --checkpoint-every 1000 --recovery-keep 1 --wandb-mode disabled \
        --ema-rate 0.99 \
        "global_batch_size=$batch" seed=42 lr_min_ratio=1.0 \
        lr_warmup_steps=0 ema=true optimizer=muon lr=3e-4 \
        muon_lr=0.0025 muon_momentum=0.95 weight_decay=0.05 \
        >"$log" 2>&1; then
    [[ -s "$out/step_20" && -s "$out/finetune_report.json" ]]
    printf '[probe] batch=%s passed\n' "$batch"
    return 0
  fi
  printf '[probe] batch=%s failed; preserving %s\n' "$batch" "$log"
  return 1
}

if [[ ! -s "$SELECTED_BATCH_FILE" ]]; then
  selected=""
  for batch in 24 20 16 12 8; do
    if probe_batch "$batch"; then
      selected="$batch"
      break
    fi
  done
  [[ -n "$selected" ]]
  printf '%s\n' "$selected" >"$SELECTED_BATCH_FILE.tmp"
  mv "$SELECTED_BATCH_FILE.tmp" "$SELECTED_BATCH_FILE"
fi
TTT_BATCH="$(<"$SELECTED_BATCH_FILE")"
printf 'selected_ttt_batch=%s\nttt_examples=%s\n' "$TTT_BATCH" "$((5000 * TTT_BATCH))"

ADAPTED="$RUN/checkpoints/muon"
if [[ ! -s "$ADAPTED/step_5000" || ! -s "$ADAPTED/finetune_report.json" ]]; then
  mkdir -p "$ADAPTED"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$DATA" --output-dir "$ADAPTED" \
      --adapt-epochs 5000 --max-steps 5000 --log-every 25 \
      --checkpoint-every 1000 --recovery-keep 5 --wandb-mode online \
      --wandb-project arc2026-drm \
      --wandb-run-name "w2048-step${CHECKPOINT_STEP}-muon5k" \
      --ema-rate 0.99 \
      "global_batch_size=$TTT_BATCH" seed=42 lr_min_ratio=1.0 \
      lr_warmup_steps=25 ema=true optimizer=muon lr=3e-4 \
      muon_lr=0.0025 muon_momentum=0.95 weight_decay=0.05
fi

METRICS="$RUN/evals/muon/step_5000/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  mkdir -p "$RUN/evals/muon"
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_muon5k_eval \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$ADAPTED/step_5000" \
      --output-dir "$RUN/evals/muon" --step 5000 \
      "global_batch_size=$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$METRICS" "$RUN/summary.json" "$TTT_BATCH" "$CHECKPOINT_STEP" <<'PY'
import json
import sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text())["metrics"]
batch = int(sys.argv[3])
checkpoint_step = int(sys.argv[4])
row = {
    "checkpoint_step": checkpoint_step,
    "optimizer": "muon",
    "ttt_steps": 5000,
    "ttt_batch": batch,
    "ttt_examples": 5000 * batch,
    "dense_accuracy": metrics["all"]["accuracy"],
    "exact_accuracy": metrics["all"]["exact_accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
}
for k in (1, 2, 5, 10, 100, 300):
    row[f"pass@{k}"] = metrics.get(
        f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
    )
Path(sys.argv[2]).write_text(json.dumps(row, indent=2) + "\n")
print(json.dumps(row, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
