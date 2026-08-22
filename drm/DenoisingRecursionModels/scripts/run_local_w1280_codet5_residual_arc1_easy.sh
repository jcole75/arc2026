#!/usr/bin/env bash
set -Eeuo pipefail

# Matched transfer test on ARC-1 easy24:
#   1. the general 1.6M-step W1280 checkpoint;
#   2. the same checkpoint plus a zero-output frozen-CodeT5 residual.
# Both receive the proven 3,500-step W1280 Adam-Atan2 TTT recipe and AIRV-32.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
SOURCE_SHA256="d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00"
CODET5_MODEL="${DRM_CODET5_MODEL_PATH:-/home/jcole75/arc2026/model_pretrained/codet5_small_nvarc_augmented}"
CODET5_SHA256="b9398e026a694dd505cba709ab46c68140c90b974e03c2853a2eef85fbc41a62"
DATA="${DRM_TRAIN_DATA:-$ROOT/data/arc1_easy24_aug32}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_step1600k_codet5_residual_arc1easy24_20260815}"
HYBRID_SOURCE_ROOT="$RUN/sources/codet5_residual"
HYBRID_SOURCE="$HYBRID_SOURCE_ROOT/step_1600000"
STEPS="${DRM_TTT_MAX_STEPS:-3500}"
BATCH="${DRM_TTT_BATCH_SIZE:-32}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-128}"
CONFIG_CONTROL=cfg_local_arc1_easy_support_w1280_halt_detached_eval
CONFIG_HYBRID=cfg_local_arc1_easy_support_w1280_codet5_residual_eval
EMA_SNAPSHOT_STEPS=("$STEPS")
if (( STEPS > 2500 )); then
  EMA_SNAPSHOT_STEPS=(2500 "$STEPS")
fi

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY"
test -s "$SOURCE"
test -s "$CODET5_MODEL/model.safetensors"
test -s "$CODET5_MODEL/tokenizer.json"
test -s "$DATA/train/dataset.json"
test -s "$DATA/test/dataset.json"
printf '%s  %s\n' "$SOURCE_SHA256" "$SOURCE" | sha256sum --check --status
printf '%s  %s\n' "$CODET5_SHA256" "$CODET5_MODEL/model.safetensors" | sha256sum --check --status

busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "$busy_processes" ]]; then
  echo "[w1280-codet5] refusing busy GPU: $busy_processes" >&2
  exit 1
fi

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
rm -f "$RUN/FAILED" "$RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$RUN/STARTED"
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
export HF_HOME="$EXT/arc2026-cache/huggingface"
export TRANSFORMERS_CACHE="$EXT/arc2026-cache/huggingface/transformers"
export TORCH_HOME="$EXT/arc2026-cache/torch"
export WANDB_DIR="$EXT/arc2026-cache/wandb"
export DRM_CODET5_MODEL_PATH="$CODET5_MODEL"

if [[ ! -s "$HYBRID_SOURCE_ROOT/conversion_manifest.json" ]]; then
  "$PY" -u initialize_codet5_residual_from_checkpoint.py \
    --source "$SOURCE" \
    --output-root "$HYBRID_SOURCE_ROOT" \
    --data-path "$DATA" \
    --codet5-model-path "$CODET5_MODEL" \
    --seed 42
fi

"$PY" - "$HYBRID_SOURCE_ROOT/conversion_manifest.json" \
  "$SOURCE" "$SOURCE_SHA256" "$CODET5_MODEL" "$CODET5_SHA256" <<'PY'
import json
from pathlib import Path
import sys

manifest_path, source, source_sha, codet5, codet5_sha = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
assert manifest["stage"] == "codet5_zero_residual_conversion"
assert manifest["source_checkpoint"] == str(Path(source).resolve())
assert manifest["source_sha256"] == source_sha
assert manifest["codet5_model_path"] == str(Path(codet5).resolve())
assert manifest["codet5_model_sha256"] == codet5_sha
assert manifest["copied_source_tensor_count"] == 27
assert manifest["legacy_tensors_byte_preserved"] is True
assert manifest["initial_codet5_residual_exactly_zero"] is True
assert Path(manifest["checkpoint"]).is_file()
PY

run_arm() {
  local arm="$1"
  local config="$2"
  local source="$3"
  local adapt="$RUN/checkpoints/$arm"
  local results="$RUN/results/$arm"
  local metrics="$results/step_${STEPS}/metrics.json"
  mkdir -p "$adapt" "$results"

  if [[ ! -s "$adapt/step_${STEPS}" ]]; then
    echo "[w1280-codet5] train arm=$arm source=$source steps=$STEPS batch=$BATCH"
    env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
      --config-name "$config" \
      --checkpoint "$source" \
      --data-path "$DATA" \
      --output-dir "$adapt" \
      --adapt-epochs "$STEPS" \
      --max-steps "$STEPS" \
      --log-every 25 \
      --checkpoint-every 500 \
      --recovery-keep 3 \
      --ema-snapshot-steps "${EMA_SNAPSHOT_STEPS[@]}" \
      --ema-rate 0.999 \
      --wandb-mode disabled \
      global_batch_size="$BATCH" \
      seed=0 \
      optimizer=adam_atan2 \
      lr=6e-5 \
      lr_warmup_steps=500 \
      lr_min_ratio=0.1 \
      weight_decay=0.1 \
      support_aux_loss=none \
      support_aux_weight=0.0 \
      augment_train=true \
      augment_dihedral=true \
      augment_color=true \
      augment_translate=true
  fi

  "$PY" - "$adapt/finetune_report.json" "$source" "$arm" "$STEPS" "$BATCH" <<'PY'
import json
import sys

report_path, source, arm, steps, batch = sys.argv[1:]
report = json.load(open(report_path, encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["source"]["checkpoint"] == source
assert adaptation["optimizer_steps"] == int(steps)
assert adaptation["global_batch_size"] == int(batch)
assert adaptation["ema"] == {
    "enabled": True,
    "rate": 0.999,
    "materialized_for_snapshots": True,
    "live_model_mutated_for_snapshots": False,
}
assert config["optimizer"] == "adam_atan2"
assert config["lr"] == 6e-5
assert config["lr_warmup_steps"] == 500
assert config["lr_min_ratio"] == 0.1
expected = "conv_codet5" if arm == "codet5_residual" else "conv"
assert config["arch"].get("support_encoder_type", "conv") == expected
PY

  if [[ ! -s "$metrics" ]]; then
    echo "[w1280-codet5] evaluate arm=$arm AIRV-32 batch=$EVAL_BATCH"
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$config" \
      --checkpoint "$adapt/step_${STEPS}" \
      --output-dir "$results" \
      --step "$STEPS" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$DATA]" \
      "data_paths_test=[$DATA]" \
      eval_seed=20260815
  fi
}

run_arm codet5_residual "$CONFIG_HYBRID" "$HYBRID_SOURCE"
run_arm control "$CONFIG_CONTROL" "$SOURCE"

"$PY" - "$RUN" "$STEPS" "$SOURCE" "$BATCH" <<'PY'
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
steps = int(sys.argv[2])
source_checkpoint = str(Path(sys.argv[3]).resolve())
optimizer_batch = int(sys.argv[4])
rows = []
for arm in ("control", "codet5_residual"):
    metrics_path = root / "results" / arm / f"step_{steps}" / "metrics.json"
    report_path = root / "checkpoints" / arm / "finetune_report.json"
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = evaluation["metrics"]
    rows.append(
        {
            "arm": arm,
            "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
            "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
            "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
            "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
            "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "lm_loss": metrics["all"]["lm_loss"],
            "training_seconds": report["runtime_seconds"][
                "training_loop_including_interval_saves"
            ],
            "evaluation_seconds": evaluation["benchmark"]["evaluation_seconds"],
            "metrics_path": str(metrics_path),
        }
    )
control, treatment = rows
summary = {
    "format_version": 1,
    "experiment": "w1280_step1600k_codet5_zero_residual_arc1easy24",
    "source_checkpoint": source_checkpoint,
    "protocol": {
        "dataset": "arc1_easy24_aug32",
        "ttt_steps": steps,
        "optimizer_batch": optimizer_batch,
        "airv_views": 32,
        "eval_seed": 20260815,
        "codet5_encoder_frozen": True,
        "codet5_initial_residual_exactly_zero": True,
    },
    "rows": rows,
    "codet5_delta_vs_control": {
        key: treatment[key] - control[key]
        for key in (
            "pass_at_1",
            "pass_at_2",
            "pass_at_5",
            "pass_at_10",
            "pass_at_32",
            "cell_accuracy",
            "lm_loss",
            "training_seconds",
            "evaluation_seconds",
        )
    },
}
path = root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

printf '%s\n' "$(date --iso-8601=seconds) summary=$RUN/summary.json" >"$RUN/COMPLETE"
trap - ERR
echo "[w1280-codet5] complete summary=$RUN/summary.json"
