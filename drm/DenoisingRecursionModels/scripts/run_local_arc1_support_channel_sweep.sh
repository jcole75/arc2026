#!/usr/bin/env bash
set -euo pipefail

# Matched zero-pretraining support-encoder capacity sweep on the existing
# query-blind ARC-AGI-1 easy24 training subset. The W512-C4 recurrent trunk,
# training exposure, seed, mean pooling, and AIRV-32 evaluation stay fixed.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
EXTERNAL_ROOT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_support_channels_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$EXTERNAL_ROOT/arc2026-runs/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$GROUP_ROOT/sources_seed42}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$GROUP_ROOT/checkpoints}"
RESULT_ROOT="${DRM_RESULT_ROOT:-$GROUP_ROOT/results}"
ARMS="${DRM_ARMS:-control64 se32 se128 se256}"

TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-64}"
GRADIENT_ACCUMULATION_STEPS="${DRM_GRADIENT_ACCUMULATION_STEPS:-1}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-512}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
TTT_COMPILE="${DRM_TTT_COMPILE:-1}"
EVAL_COMPILE="${DRM_EVAL_COMPILE:-1}"
ALLOW_BUSY_GPU="${DRM_ALLOW_BUSY_GPU:-0}"
WORKER_LOG="${DRM_WORKER_LOG:-}"

if [[ -n "$WORKER_LOG" ]]; then
  mkdir -p "$(dirname "$WORKER_LOG")"
  exec >>"$WORKER_LOG" 2>&1
fi

declare -A CONFIGS=(
  [control64]=cfg_local_arc1_easy_support_eval
  [se32]=cfg_local_arc1_easy_support_eval_se32
  [se128]=cfg_local_arc1_easy_support_eval_se128
  [se256]=cfg_local_arc1_easy_support_eval_se256
)
declare -A CHANNELS=(
  [control64]=64
  [se32]=32
  [se128]=128
  [se256]=256
)

cd "$ROOT_DIR"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[support-channels] Python is not executable: $PYTHON_BIN" >&2
  exit 1
fi
if ! findmnt -T "$EXTERNAL_ROOT" >/dev/null 2>&1; then
  echo "[support-channels] external output volume is not mounted: $EXTERNAL_ROOT" >&2
  exit 1
fi
if [[ ! -s "$DATA_PATH/train/dataset.json" || ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "[support-channels] ARC-1 easy24 dataset is incomplete: $DATA_PATH" >&2
  exit 1
fi
if [[ "$ALLOW_BUSY_GPU" != "1" ]]; then
  busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -n "$busy_processes" ]]; then
    echo "[support-channels] refusing to share a busy GPU; active PIDs: $(tr '\n' ' ' <<<"$busy_processes")" >&2
    echo "[support-channels] wait for release or explicitly set DRM_ALLOW_BUSY_GPU=1" >&2
    exit 1
  fi
fi

for arm in $ARMS; do
  if [[ -z "${CONFIGS[$arm]+x}" ]]; then
    echo "[support-channels] unknown arm: $arm" >&2
    exit 1
  fi
done

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT" "$RESULT_ROOT"

if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "[support-channels] incomplete source root already exists: $SOURCE_ROOT" >&2
    exit 1
  fi
  echo "[support-channels] initializing matched step-0 sources"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" "$ROOT_DIR/initialize_untrained_support_variants.py" \
      --data-path "$DATA_PATH" \
      --output-root "$SOURCE_ROOT" \
      --seed 42 \
      --global-batch-size "$TTT_BATCH_SIZE" \
      --variant control64=cfg_local_arc1_easy_support_eval \
      --variant se32=cfg_local_arc1_easy_support_eval_se32 \
      --variant se128=cfg_local_arc1_easy_support_eval_se128 \
      --variant se256=cfg_local_arc1_easy_support_eval_se256
fi

validate_source() {
  local arm="$1" checkpoint="$2" expected_channels="$3"
  "$PYTHON_BIN" - "$arm" "$checkpoint" "$expected_channels" <<'PY'
import sys
from pathlib import Path
import torch

arm, checkpoint_path, expected_channels = sys.argv[1:]
checkpoint = Path(checkpoint_path)
assert checkpoint.is_file(), checkpoint
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert int(payload["total_steps"]) == 0
assert payload["optimizer_state_dicts"] == []
assert payload["initialization"]["architecture"] == arm
assert int(payload["initialization"]["seed"]) == 42
arch = payload["config"]["arch"]
assert int(arch["hidden_size"]) == 512
assert int(arch["L_cycles"]) == 4
assert int(arch["support_encoder_channels"]) == int(expected_channels)
assert bool(arch["support_context"]) is True
assert bool(arch["support_diffmap"]) is False
assert arch["support_pooling"] == "mean"
PY
}

validate_adaptation() {
  local report="$1" source_checkpoint="$2" expected_channels="$3"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$source_checkpoint" "$expected_channels" \
    "$TTT_STEPS" "$TTT_BATCH_SIZE" "$GRADIENT_ACCUMULATION_STEPS" 2>/dev/null <<'PY'
import json
from pathlib import Path
import sys

report_path, source_checkpoint, channels, steps, microbatch, accumulation = sys.argv[1:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["stage"] == "full_weight_ttt"
assert report["source"]["checkpoint"] == source_checkpoint
assert int(report["source"]["step"]) == 0
assert int(adaptation["optimizer_steps"]) == int(steps)
assert int(adaptation["microbatch_size"]) == int(microbatch)
assert int(adaptation["gradient_accumulation_steps"]) == int(accumulation)
assert int(adaptation["optimizer_batch_size"]) == int(microbatch) * int(accumulation)
assert int(config["arch"]["hidden_size"]) == 512
assert int(config["arch"]["L_cycles"]) == 4
assert int(config["arch"]["support_encoder_channels"]) == int(channels)
assert bool(config["arch"]["support_diffmap"]) is False
assert config["arch"]["support_pooling"] == "mean"
assert Path(adaptation["checkpoint"]).is_file()
PY
}

validate_metrics() {
  local metrics="$1" adapted_checkpoint="$2"
  [[ -s "$metrics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$adapted_checkpoint" 2>/dev/null <<'PY'
import json
import math
from pathlib import Path
import sys

metrics_path, adapted_checkpoint = sys.argv[1:]
payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
assert payload["checkpoint"] == adapted_checkpoint
metrics = payload["metrics"]
for key in (
    "ARC/arc1_easy/pass@1",
    "ARC/arc1_easy/pass@2",
    "ARC/arc1_easy/pass@5",
    "ARC/arc1_easy/pass@10",
    "ARC/arc1_easy/pass@32",
):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
assert math.isfinite(float(metrics["all"]["lm_loss"]))
PY
}

run_arm() {
  local arm="$1"
  local config_name="${CONFIGS[$arm]}"
  local channels="${CHANNELS[$arm]}"
  local source_checkpoint="$SOURCE_ROOT/$arm/step_0"
  local adapt_dir="$ADAPT_ROOT/$arm"
  local adapted_checkpoint="$adapt_dir/step_${TTT_STEPS}"
  local report="$adapt_dir/finetune_report.json"
  local eval_dir="$RESULT_ROOT/$arm"
  local metrics="$eval_dir/step_${TTT_STEPS}/metrics.json"

  validate_source "$arm" "$source_checkpoint" "$channels"
  if validate_metrics "$metrics" "$adapted_checkpoint"; then
    echo "[support-channels] arm=$arm already complete metrics=$metrics"
    return
  fi

  if validate_adaptation "$report" "$source_checkpoint" "$channels"; then
    echo "[support-channels] arm=$arm reusing adaptation=$adapted_checkpoint"
  else
    if [[ -e "$report" || -e "$adapted_checkpoint" ]]; then
      echo "[support-channels] invalid partial adaptation: $adapt_dir" >&2
      exit 1
    fi
    mkdir -p "$adapt_dir"
    ttt_env=(PYTHONPATH="$ROOT_DIR")
    if [[ "$TTT_COMPILE" == "1" ]]; then
      ttt_env+=(TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/ttt_$arm")
    else
      ttt_env+=(DISABLE_COMPILE=1)
    fi
    echo "[support-channels] train arm=$arm channels=$channels steps=$TTT_STEPS microbatch=$TTT_BATCH_SIZE accumulation=$GRADIENT_ACCUMULATION_STEPS"
    env -u DISABLE_COMPILE "${ttt_env[@]}" \
      "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
        --config-name "$config_name" \
        --checkpoint "$source_checkpoint" \
        --data-path "$DATA_PATH" \
        --output-dir "$adapt_dir" \
        --adapt-epochs "$TTT_EPOCHS" \
        --max-steps "$TTT_STEPS" \
        --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
        --log-every "$LOG_EVERY" \
        "global_batch_size=$TTT_BATCH_SIZE"
    validate_adaptation "$report" "$source_checkpoint" "$channels"
  fi

  eval_env=(PYTHONPATH="$ROOT_DIR")
  if [[ "$EVAL_COMPILE" == "1" ]]; then
    eval_env+=(TORCHINDUCTOR_CACHE_DIR="$GROUP_ROOT/compile_cache/eval_$arm")
  else
    eval_env+=(DISABLE_COMPILE=1)
  fi
  echo "[support-channels] evaluate arm=$arm AIRV-32 batch=$EVAL_BATCH_SIZE"
  mkdir -p "$eval_dir"
  env -u DISABLE_COMPILE "${eval_env[@]}" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$config_name" \
      --checkpoint "$adapted_checkpoint" \
      --output-dir "$eval_dir" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
  validate_metrics "$metrics" "$adapted_checkpoint"
}

echo "[support-channels] dataset=$DATA_PATH"
echo "[support-channels] arms=$ARMS steps=$TTT_STEPS microbatch=$TTT_BATCH_SIZE accumulation=$GRADIENT_ACCUMULATION_STEPS optimizer_batch=$((TTT_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)) AIRV=32"
for arm in $ARMS; do
  run_arm "$arm"
done

"$PYTHON_BIN" - "$RESULT_ROOT" "$ADAPT_ROOT" "$SOURCE_ROOT" "$TTT_STEPS" <<'PY'
import json
import os
from pathlib import Path
import sys

result_root, adapt_root, source_root = map(Path, sys.argv[1:4])
steps = int(sys.argv[4])
manifest = json.loads(
    (source_root / "initialization_manifest.json").read_text(encoding="utf-8")
)
rows = []
for arm, channels in (("se32", 32), ("control64", 64), ("se128", 128), ("se256", 256)):
    report_path = adapt_root / arm / "finetune_report.json"
    metrics_path = result_root / arm / f"step_{steps}" / "metrics.json"
    if not (report_path.is_file() and metrics_path.is_file()):
        continue
    report = json.loads(report_path.read_text(encoding="utf-8"))
    evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = evaluation["metrics"]
    rows.append(
        {
            "arm": arm,
            "support_encoder_channels": channels,
            "dense_parameters": manifest["variants"][arm]["dense_parameters"],
            "ttt_steps": report["adaptation"]["optimizer_steps"],
            "microbatch_size": report["adaptation"]["microbatch_size"],
            "gradient_accumulation_steps": report["adaptation"]["gradient_accumulation_steps"],
            "optimizer_batch_size": report["adaptation"]["optimizer_batch_size"],
            "ttt_seconds": report["runtime_seconds"]["training_loop_including_interval_saves"],
            "ttt_peak_allocated_gib": report["memory"]["cuda_peak_allocated_gib"],
            "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
            "pass_at_1": metrics["ARC/arc1_easy/pass@1"],
            "pass_at_2": metrics["ARC/arc1_easy/pass@2"],
            "pass_at_5": metrics["ARC/arc1_easy/pass@5"],
            "pass_at_10": metrics["ARC/arc1_easy/pass@10"],
            "pass_at_32": metrics["ARC/arc1_easy/pass@32"],
            "cell_accuracy": metrics["all"]["accuracy"],
            "lm_loss": metrics["all"]["lm_loss"],
            "metrics_path": str(metrics_path.resolve()),
        }
    )
ranking = sorted(
    rows,
    key=lambda row: (
        row["pass_at_32"],
        row["pass_at_10"],
        row["pass_at_2"],
        row["cell_accuracy"],
        -row["lm_loss"],
    ),
    reverse=True,
)
summary = {
    "format_version": 1,
    "experiment": "w512_c4_support_encoder_channel_sweep",
    "selection_suite": "query-blind easy24 ARC-AGI-1 training subset; engineering signal only",
    "fixed": {
        "hidden_size": 512,
        "L_cycles": 4,
        "support_pooling": "mean",
        "support_diffmap": False,
        "support_max_examples": 8,
        "seed": 42,
        "airv_views": 32,
    },
    "rows": rows,
    "ranking": [row["arm"] for row in ranking],
}
path = result_root / "summary.json"
temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "[support-channels] complete summary=$RESULT_ROOT/summary.json"
