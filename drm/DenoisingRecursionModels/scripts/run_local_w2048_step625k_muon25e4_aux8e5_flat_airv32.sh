#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_625000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
EVAL_DATA="${DRM_EVAL_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug32}"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step625k_muon25e4_aux8e5_flat_airv32_20260730}"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_airv32_eval"

cd "$ROOT"
[[ -x "$PY" && -s "$SOURCE" && -s "$TRAIN_DATA/eval_suite_manifest.json" && -s "$EVAL_DATA/eval_suite_manifest.json" ]]
mkdir -p "$RUN/checkpoints/muon" "$RUN/evals/muon"
exec > >(tee -a "$RUN/run.log") 2>&1

printf 'source=%s\nsource_sha256=%s\ntrain_data=%s\neval_data=%s\n' \
  "$SOURCE" "$(sha256sum "$SOURCE" | awk '{print $1}')" "$TRAIN_DATA" "$EVAL_DATA"
printf 'optimizer=muon\nmuon_lr=0.0025\naux_adam_lr=0.00008\n' \
  'momentum=0.95\nweight_decay=0.05\nflat_lr=true\nwarmup_steps=25\nema=0.99\n' \
  'ttt_steps=1000\nttt_batch=20\nttt_examples=20000\nairv=32\nstarted_at='"$(date -Is)"'\n'

ADAPTED="$RUN/checkpoints/muon"
if [[ ! -s "$ADAPTED/step_1000" || ! -s "$ADAPTED/finetune_report.json" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$ADAPTED" --adapt-epochs 1000 --max-steps 1000 \
      --log-every 25 --checkpoint-every 250 --recovery-keep 5 \
      --wandb-mode online --wandb-project arc2026-drm \
      --wandb-run-name w2048-step625k-muon25e4-aux8e5-flat-airv32 \
      --ema-rate 0.99 "global_batch_size=20" seed=42 \
      lr_min_ratio=1.0 lr_warmup_steps=25 ema=true optimizer=muon \
      lr=8e-5 muon_lr=0.0025 muon_momentum=0.95 weight_decay=0.05
fi

METRICS="$RUN/evals/muon/step_1000/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  env -u DISABLE_COMPILE PYTHONPATH="$ROOT" \
    TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/torchinductor_drm_w2048_muon25e4_aux8e5_airv32 \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$ADAPTED/step_1000" --output-dir "$RUN/evals/muon" \
      --step 1000 global_batch_size=256 "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed=4242
fi
[[ -s "$METRICS" ]]

"$PY" - "$METRICS" "$RUN/summary.json" <<'PY'
import json
import sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text())["metrics"]
row = {
    "checkpoint_step": 625000,
    "optimizer": "muon",
    "muon_lr": 0.0025,
    "aux_adam_lr": 8e-5,
    "ttt_steps": 1000,
    "ttt_batch": 20,
    "ttt_examples": 20000,
    "dense_accuracy": metrics["all"]["accuracy"],
    "exact_accuracy": metrics["all"]["exact_accuracy"],
    "lm_loss": metrics["all"]["lm_loss"],
}
for k in (1, 2, 5, 10, 32):
    row[f"pass@{k}"] = metrics.get(
        f"ARC/arc2_holdout30/pass@{k}", metrics.get(f"ARC/pass@{k}")
    )
Path(sys.argv[2]).write_text(json.dumps(row, indent=2) + "\n")
print(json.dumps(row, indent=2))
PY

touch "$RUN/COMPLETE"
printf 'completed_at=%s\n' "$(date -Is)"
