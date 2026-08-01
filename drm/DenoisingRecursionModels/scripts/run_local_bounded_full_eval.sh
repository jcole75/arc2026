#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="${1:-$ROOT/checkpoints/drm_w1024_nvarcv2_80_arcmega15_arcgen2_5_20260714_185448/step_15000}"
DATA_PATH="${2:-$ROOT/data/arc_checkpoint_eval_suite_aug1000}"
RUN_NAME="${3:-bounded_step15000_ttt2k_aug1000}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-32}"
TTT_ADAPT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-2000}"
TTT_MAX_STEPS="${DRM_TTT_MAX_STEPS:-2000}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-256}"
EVAL_CONFIG_NAME="${DRM_EVAL_CONFIG_NAME:-cfg_full_ttt_airv_eval}"
TTT_RESUME="${DRM_TTT_RESUME:-0}"

ADAPT_DIR="${DRM_ADAPT_DIR:-$ROOT/checkpoints/full_ttt_airv/$RUN_NAME}"
EVAL_DIR="${DRM_EVAL_DIR:-$ROOT/results/full_ttt_airv/$RUN_NAME}"
mkdir -p "$ADAPT_DIR" "$EVAL_DIR"

cd "$ROOT"

# The batch sizes are deliberately independent: full-weight TTT and inference
# have very different memory envelopes.  Keep TTT eager by default because it
# is the memory-constrained stage; set DRM_TTT_COMPILE=1 only after probing the
# exact device/checkpoint/batch combination.
TTT_ENV=()
if [[ "${DRM_TTT_COMPILE:-0}" != "1" ]]; then
  TTT_ENV+=(DISABLE_COMPILE=1)
else
  TTT_ENV+=(-u DISABLE_COMPILE)
fi
TTT_WANDB_ARGS=()
if [[ -n "${DRM_WANDB_MODE:-}" ]]; then
  TTT_WANDB_ARGS+=(--wandb-mode "$DRM_WANDB_MODE")
  TTT_WANDB_ARGS+=(--wandb-project "${DRM_WANDB_PROJECT:-arc2026-drm}")
  TTT_WANDB_ARGS+=(--wandb-run-name "${DRM_WANDB_RUN_NAME:-$RUN_NAME-ttt}")
  if [[ -n "${DRM_WANDB_RUN_ID:-}" ]]; then
    TTT_WANDB_ARGS+=(--wandb-run-id "$DRM_WANDB_RUN_ID")
  fi
fi
TTT_RECOVERY_ARGS=()
if [[ "$TTT_RESUME" == "1" ]]; then
  TTT_RECOVERY_ARGS+=(--resume)
elif [[ "$TTT_RESUME" != "0" ]]; then
  echo "DRM_TTT_RESUME must be 0 or 1, found: $TTT_RESUME" >&2
  exit 2
fi
env "${TTT_ENV[@]}" PYTHONPATH="$ROOT" "$PYTHON" finetune_checkpoint.py \
  --config-name "$EVAL_CONFIG_NAME" \
  --checkpoint "$SOURCE_CHECKPOINT" \
  --data-path "$DATA_PATH" \
  --output-dir "$ADAPT_DIR" \
  --adapt-epochs "$TTT_ADAPT_EPOCHS" \
  --max-steps "$TTT_MAX_STEPS" \
  --log-every 25 \
  "${TTT_RECOVERY_ARGS[@]}" \
  "${TTT_WANDB_ARGS[@]}" \
  "global_batch_size=$TTT_BATCH_SIZE"

ADAPTED_CHECKPOINT="$(PYTHONPATH="$ROOT" "$PYTHON" - "$ADAPT_DIR/latest_checkpoint.json" "$ADAPT_DIR" <<'PY'
import json
from pathlib import Path
import sys

metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(Path(sys.argv[2]) / metadata["checkpoint"])
PY
)"

# Training and inference have independent memory envelopes.  Compiled batch-64
# inference used only 3.5 GiB on the RTX 3090, so future sweeps default to a
# substantially larger batch.  Set DRM_EVAL_BATCH_SIZE=512 for a more
# aggressive run, or lower it if another process is sharing the GPU.
env -u DISABLE_COMPILE \
PYTHONPATH="$ROOT" \
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor_drm_eval}" \
"$PYTHON" evaluate_checkpoint.py \
  --config-name "$EVAL_CONFIG_NAME" \
  --checkpoint "$ADAPTED_CHECKPOINT" \
  --output-dir "$EVAL_DIR" \
  "global_batch_size=$EVAL_BATCH_SIZE" \
  "data_paths=[$DATA_PATH]" \
  "data_paths_test=[$DATA_PATH]"

echo "[full-eval] adapted_checkpoint=$ADAPTED_CHECKPOINT"
echo "[full-eval] results=$EVAL_DIR"
