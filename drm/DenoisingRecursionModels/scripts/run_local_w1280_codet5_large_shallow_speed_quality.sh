#!/usr/bin/env bash
set -Eeuo pipefail

# Test whether early exits from the inherited CodeT5-large encoder preserve the
# ARC1 target-tuning gain while delivering at least 10x encoder throughput.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
MODEL="${DRM_CODET5_LARGE_MODEL_PATH:-/kaggle/input/codet5-large}"
DATA="${DRM_TRAIN_DATA:-$ROOT/data/arc1_easy24_aug32}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_codet5_large_shallow_speed_quality_20260816}"
STEPS="${DRM_TTT_MAX_STEPS:-3500}"
BATCH="${DRM_TTT_BATCH_SIZE:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-32}"
EMA_SNAPSHOT_STEPS=("$STEPS")
if (( STEPS > 2500 )); then
  EMA_SNAPSHOT_STEPS=(2500 "$STEPS")
fi
SOURCE_SHA256=d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00
MODEL_SHA256=c2b6a121f45589a9fd20d618c192cd7253be1ab686139540fb8ed90e2bc7f6ce

findmnt -T "$EXT" >/dev/null
test -x "$PY"
test -s "$SOURCE"
test -s "$MODEL/pytorch_model.bin"
test -s "$DATA/train/dataset.json"
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum --check --status
printf '%s  %s\n' "$MODEL_SHA256" "$MODEL/pytorch_model.bin" | sha256sum --check --status

busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
[[ -z "$busy" ]] || { echo "local GPU is busy: $busy" >&2; exit 1; }

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled USE_TF=0 TRANSFORMERS_NO_TF=1 DISABLE_COMPILE=1
export HF_HOME="$EXT/arc2026-cache/huggingface"
export HF_HUB_CACHE="$EXT/arc2026-cache/huggingface/hub"
export TRANSFORMERS_CACHE="$EXT/arc2026-cache/huggingface/transformers"
export TORCH_HOME="$EXT/arc2026-cache/torch"
export WANDB_DIR="$EXT/arc2026-cache/wandb"
export DRM_CODET5_LARGE_MODEL_PATH="$MODEL"

for layers in 2 3 4; do
  arm="large_fast${layers}_edit"
  config="cfg_local_arc1_easy_support_w1280_edit_codet5_large_fast${layers}_eval"
  source_root="$RUN/sources/$arm"
  source_variant="$source_root/step_1600000"
  checkpoint_root="$RUN/checkpoints/$arm"
  result_root="$RUN/results/$arm"

  if [[ ! -s "$source_variant" ]]; then
    "$PY" -u initialize_codet5_residual_from_checkpoint.py \
      --source "$SOURCE" --output-root "$source_root" --data-path "$DATA" \
      --config-name "$config" --codet5-model-path "$MODEL" --seed 42
  fi
  if [[ ! -s "$checkpoint_root/step_$STEPS" ]]; then
    "$PY" -u finetune_checkpoint.py \
      --config-name "$config" --checkpoint "$source_variant" \
      --data-path "$DATA" --output-dir "$checkpoint_root" \
      --adapt-epochs "$STEPS" --max-steps "$STEPS" --log-every 25 \
      --checkpoint-every 500 --recovery-keep 3 \
      --ema-snapshot-steps "${EMA_SNAPSHOT_STEPS[@]}" --ema-rate 0.999 \
      --wandb-mode disabled global_batch_size="$BATCH" seed=0 \
      optimizer=adam_atan2 lr=6e-5 lr_warmup_steps=500 lr_min_ratio=0.1 \
      weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true
  fi
  if [[ ! -s "$result_root/step_$STEPS/metrics.json" ]]; then
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$config" --checkpoint "$checkpoint_root/step_$STEPS" \
      --output-dir "$result_root" --step "$STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" eval_seed=20260815
  fi
done

"$PY" - "$RUN" "$STEPS" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
step = int(sys.argv[2])
rows = []
for layers in (2, 3, 4):
    arm = f"large_fast{layers}_edit"
    metrics_path = root / "results" / arm / f"step_{step}" / "metrics.json"
    report_path = root / "checkpoints" / arm / "finetune_report.json"
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = metrics_payload["metrics"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows.append({
        "arm": arm,
        "encoder_layers": layers,
        **{f"pass_at_{k}": metrics[f"ARC/arc1_easy/pass@{k}"] for k in (1, 2, 5, 10, 32)},
        "cell_accuracy": metrics["all"]["accuracy"],
        "lm_loss": metrics["all"]["lm_loss"],
        "training_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
        "evaluation_seconds": metrics_payload["benchmark"]["evaluation_seconds"],
        "metrics_path": str(metrics_path),
    })
payload = {
    "format_version": 1,
    "status": "complete",
    "protocol": {
        "dataset": "arc1_easy24_aug32",
        "steps": step,
        "optimizer_batch": 32,
        "airv_views": 32,
        "encoder_weights_reinitialized": False,
        "new_residual_and_edit_paths_zero_initialized": True,
    },
    "rows": rows,
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[codet5-shallow] complete summary=$RUN/summary.json"
