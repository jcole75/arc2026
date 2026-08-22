#!/usr/bin/env bash
set -euo pipefail

# Frozen project-trained CodeT5-small encoder -> W512 DRM pilot. The CodeT5
# tokenizer/encoder is input-only; DRM retains its 13-token ARC output head.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
DATA_PATH="${DRM_EVAL_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
CODET5_MODEL_PATH="${DRM_CODET5_MODEL_PATH:-/kaggle/input/codet5_small}"
EXTERNAL_ROOT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_codet5_support_ttt2k_airv32_seed42}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$EXTERNAL_ROOT/arc2026-runs/$GROUP_ID}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$GROUP_ROOT/sources_seed42}"
ADAPT_ROOT="${DRM_ADAPT_ROOT:-$GROUP_ROOT/checkpoints/codet5_frozen}"
RESULT_ROOT="${DRM_RESULT_ROOT:-$GROUP_ROOT/results/codet5_frozen}"
WORKER_LOG="${DRM_WORKER_LOG:-}"

TTT_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2000}"
TTT_MICROBATCH="${DRM_TTT_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_STEPS="${DRM_GRADIENT_ACCUMULATION_STEPS:-16}"
OPTIMIZER_BATCH=$((TTT_MICROBATCH * GRADIENT_ACCUMULATION_STEPS))
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-128}"
LOG_EVERY="${DRM_LOG_EVERY:-100}"
ALLOW_BUSY_GPU="${DRM_ALLOW_BUSY_GPU:-0}"
CONFIG_NAME="cfg_local_arc1_easy_support_eval_codet5"

if [[ -n "$WORKER_LOG" ]]; then
  mkdir -p "$(dirname "$WORKER_LOG")"
  exec >>"$WORKER_LOG" 2>&1
fi

cd "$ROOT_DIR"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[codet5-support] Python is not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -d "$CODET5_MODEL_PATH" ]]; then
  echo "[codet5-support] configured model path is unavailable: $CODET5_MODEL_PATH" >&2
  echo "[codet5-support] expected authoritative Kaggle path: /kaggle/input/codet5_small" >&2
  exit 1
fi
for required in config.json tokenizer.json; do
  if [[ ! -s "$CODET5_MODEL_PATH/$required" ]]; then
    echo "[codet5-support] missing CodeT5 asset: $CODET5_MODEL_PATH/$required" >&2
    exit 1
  fi
done
if [[ ! -s "$CODET5_MODEL_PATH/model.safetensors" && ! -s "$CODET5_MODEL_PATH/pytorch_model.bin" ]]; then
  echo "[codet5-support] no CodeT5 model weights under $CODET5_MODEL_PATH" >&2
  exit 1
fi
if ! findmnt -T "$EXTERNAL_ROOT" >/dev/null 2>&1; then
  echo "[codet5-support] external output volume is not mounted: $EXTERNAL_ROOT" >&2
  exit 1
fi
if [[ ! -s "$DATA_PATH/train/dataset.json" || ! -s "$DATA_PATH/test/dataset.json" ]]; then
  echo "[codet5-support] ARC-1 easy24 dataset is incomplete: $DATA_PATH" >&2
  exit 1
fi
if [[ "$ALLOW_BUSY_GPU" != "1" ]]; then
  busy_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -n "$busy_processes" ]]; then
    echo "[codet5-support] refusing to share a busy GPU; active PIDs: $(tr '\n' ' ' <<<"$busy_processes")" >&2
    exit 1
  fi
fi

mkdir -p "$GROUP_ROOT" "$ADAPT_ROOT" "$RESULT_ROOT"
SOURCE_CHECKPOINT="$SOURCE_ROOT/codet5_frozen/step_0"
if [[ ! -s "$SOURCE_ROOT/initialization_manifest.json" ]]; then
  if [[ -e "$SOURCE_ROOT" ]]; then
    echo "[codet5-support] incomplete source root already exists: $SOURCE_ROOT" >&2
    exit 1
  fi
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    DRM_CODET5_MODEL_PATH="$CODET5_MODEL_PATH" \
    "$PYTHON_BIN" "$ROOT_DIR/initialize_untrained_support_variants.py" \
      --data-path "$DATA_PATH" \
      --output-root "$SOURCE_ROOT" \
      --seed 42 \
      --global-batch-size "$OPTIMIZER_BATCH" \
      --variant control64=cfg_local_arc1_easy_support_eval \
      --variant codet5_frozen="$CONFIG_NAME"
fi

"$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$CODET5_MODEL_PATH" <<'PY'
from pathlib import Path
import sys
import torch

checkpoint_path, model_path = sys.argv[1:]
checkpoint = Path(checkpoint_path)
assert checkpoint.is_file(), checkpoint
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
arch = payload["config"]["arch"]
assert payload["stage"] == "untrained_support_variant_initialization"
assert int(payload["step"]) == 0
assert payload["initialization"]["architecture"] == "codet5_frozen"
assert int(arch["hidden_size"]) == 512
assert arch["support_encoder_type"] == "codet5"
assert arch["support_codet5_model_path"] == model_path
assert bool(arch["support_codet5_freeze"]) is True
heads = [
    tensor
    for name, tensor in payload["model_state_dict"].items()
    if name.endswith("core.lm_head.weight")
]
assert len(heads) == 1 and int(heads[0].shape[0]) == 13
PY

ADAPTED_CHECKPOINT="$ADAPT_ROOT/step_${TTT_STEPS}"
REPORT="$ADAPT_ROOT/finetune_report.json"
if [[ ! -s "$REPORT" || ! -s "$ADAPTED_CHECKPOINT" ]]; then
  echo "[codet5-support] train steps=$TTT_STEPS microbatch=$TTT_MICROBATCH accumulation=$GRADIENT_ACCUMULATION_STEPS optimizer_batch=$OPTIMIZER_BATCH"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    DRM_CODET5_MODEL_PATH="$CODET5_MODEL_PATH" \
    "$PYTHON_BIN" "$ROOT_DIR/finetune_checkpoint.py" \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA_PATH" \
      --output-dir "$ADAPT_ROOT" \
      --adapt-epochs "$TTT_EPOCHS" \
      --max-steps "$TTT_STEPS" \
      --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
      --log-every "$LOG_EVERY" \
      "global_batch_size=$TTT_MICROBATCH"
fi

METRICS="$RESULT_ROOT/step_${TTT_STEPS}/metrics.json"
if [[ ! -s "$METRICS" ]]; then
  echo "[codet5-support] evaluate AIRV-32 batch=$EVAL_BATCH_SIZE"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    DRM_CODET5_MODEL_PATH="$CODET5_MODEL_PATH" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$CONFIG_NAME" \
      --checkpoint "$ADAPTED_CHECKPOINT" \
      --output-dir "$RESULT_ROOT" \
      "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" \
      "data_paths_test=[$DATA_PATH]"
fi

echo "[codet5-support] complete metrics=$METRICS"
