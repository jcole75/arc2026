#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" && -x "$REMOTE_BASE/venv/bin/python" ]]; then
  PYTHON_BIN="$REMOTE_BASE/venv/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
SOURCE_CHECKPOINT="${1:?checkpoint path required}"
BRANCH="${2:?branch name required}"
PRETRAIN_STEP="${3:?pretraining step required}"
GROUP_ID="${DRM_LONG_GROUP_ID:-drm_w1280_c4_long_2week_20260721}"
if [[ -n "${DRM_EVAL_CONFIG_NAME:-}" ]]; then
  EVAL_CONFIG_NAME="$DRM_EVAL_CONFIG_NAME"
elif [[ "$BRANCH" == *vicreg* ]]; then
  # A VICReg-pretrained checkpoint can be evaluated without the auxiliary,
  # but the branch-matched TTT experiment intentionally retains it.
  EVAL_CONFIG_NAME="cfg_full_ttt_airv_support_w1280_c4_vicreg_eval"
else
  EVAL_CONFIG_NAME="cfg_full_ttt_airv_support_w1280_c4_eval"
fi
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE:-160}"
TTT_STEPS="${DRM_TTT_MAX_STEPS:-20000}"
TTT_EPOCHS="${DRM_TTT_ADAPT_EPOCHS:-$TTT_STEPS}"
TTT_COMPILE="${DRM_TTT_COMPILE:-1}"
TTT_RESUME="${DRM_TTT_RESUME:-0}"
INFERENCE_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-1024}"
AIRV_VIEWS="${DRM_AIRV_VIEWS:-1000}"
ARCH_CACHE_TAG="${DRM_ARCH_CACHE_TAG:-w1280_c4}"
EVAL_DATA_PATH="${DRM_EVAL_DATA_PATH:-$REMOTE_BASE/data/arc_checkpoint_eval_suite_aug1000}"
EVAL_NAME="${GROUP_ID}_${BRANCH}_step${PRETRAIN_STEP}_ttt${TTT_STEPS}_airv${AIRV_VIEWS}"
ADAPT_DIR="$REMOTE_BASE/checkpoints/long_pretrain_evals/$EVAL_NAME"
EVAL_DIR="$REMOTE_BASE/runs/$GROUP_ID/evals/$BRANCH/step_$PRETRAIN_STEP"
METRICS_MARKER="$EVAL_DIR/PUBLISHED_WANDB"

wandb_safe_id() {
  "$PYTHON_BIN" - "$1" <<'PY'
import hashlib
import sys

value = sys.argv[1]
limit = 128
if len(value) <= limit:
    print(value)
else:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    prefix = value[: limit - len(digest) - 1]
    print(f"{prefix}-{digest}")
PY
}

WANDB_TTT_ID="$(wandb_safe_id "$EVAL_NAME-ttt")"
WANDB_EVAL_ID="$(wandb_safe_id "$EVAL_NAME")"

if [[ ! -s "$SOURCE_CHECKPOINT" ]]; then
  echo "missing source checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
fi
if [[ -e "$METRICS_MARKER" ]]; then
  echo "[full-eval] already complete and published: $EVAL_DIR"
  exit 0
fi

cd "$ROOT_DIR"
# shellcheck source=/dev/null
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=online
export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-drm}"
export WANDB_DIR="${WANDB_DIR:-$REMOTE_BASE/runs/$GROUP_ID/wandb}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$REMOTE_BASE/cache/torchinductor_drm_${ARCH_CACHE_TAG}_eval}"
mkdir -p "$EVAL_DIR" "$WANDB_DIR" "$TORCHINDUCTOR_CACHE_DIR"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WANDB_API_KEY is unavailable; refusing an offline milestone eval" >&2
  exit 1
fi

DRM_PYTHON="$PYTHON_BIN" \
DRM_EVAL_CONFIG_NAME="$EVAL_CONFIG_NAME" \
DRM_TTT_BATCH_SIZE="$TTT_BATCH_SIZE" \
DRM_TTT_ADAPT_EPOCHS="$TTT_EPOCHS" \
DRM_TTT_MAX_STEPS="$TTT_STEPS" \
DRM_TTT_COMPILE="$TTT_COMPILE" \
DRM_TTT_RESUME="$TTT_RESUME" \
DRM_EVAL_BATCH_SIZE="$INFERENCE_BATCH_SIZE" \
DRM_ADAPT_DIR="$ADAPT_DIR" \
DRM_EVAL_DIR="$EVAL_DIR" \
DRM_WANDB_MODE=online \
DRM_WANDB_PROJECT="$WANDB_PROJECT" \
DRM_WANDB_RUN_NAME="$WANDB_TTT_ID" \
DRM_WANDB_RUN_ID="$WANDB_TTT_ID" \
bash "$ROOT_DIR/scripts/run_local_bounded_full_eval.sh" \
  "$SOURCE_CHECKPOINT" "$EVAL_DATA_PATH" "$EVAL_NAME"

METRICS_FILE="$(find "$EVAL_DIR" -type f -name metrics.json -print -quit)"
if [[ -z "$METRICS_FILE" || ! -s "$METRICS_FILE" ]]; then
  echo "full evaluation ended without metrics under $EVAL_DIR" >&2
  exit 1
fi
"$PYTHON_BIN" scripts/log_eval_metrics_wandb.py "$METRICS_FILE" \
  --project "$WANDB_PROJECT" \
  --name "$WANDB_EVAL_ID" \
  --run-id "$WANDB_EVAL_ID" \
  --group "$GROUP_ID" \
  --pretrain-step "$PRETRAIN_STEP" \
  --branch "$BRANCH"
touch "$METRICS_MARKER"
echo "[full-eval] complete metrics=$METRICS_FILE"
