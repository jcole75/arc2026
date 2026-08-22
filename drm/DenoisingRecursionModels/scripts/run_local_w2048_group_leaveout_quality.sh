#!/usr/bin/env bash
set -euo pipefail

# Support-only, zero-update gate for structured leave-out quality scoring.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE_ROOT="${DRM_SOURCE_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints}"
CHECKPOINT="${DRM_CHECKPOINT:-$SOURCE_ROOT/step_3500}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$SOURCE_ROOT/all_config.yaml}"
CHECKPOINT_SHA256=0e525ffb02e41be911d99de06e0e241155d92f63d0e1a5ba1c5c0db5670775c2
DATA="${DRM_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_gt_margin_order_gap_20260809/GT_MARGIN_ORDER_GAP_COMPLETE}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_group_leaveout_quality_20260809}"

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY" || { echo "missing Python environment: $PY" >&2; exit 1; }
test -s "$CHECKPOINT" || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
test -s "$SOURCE_CONFIG" || { echo "missing source config: $SOURCE_CONFIG" >&2; exit 1; }
test -s "$DATA/train/all__inputs.npy" || { echo "missing support data" >&2; exit 1; }
echo "$CHECKPOINT_SHA256  $CHECKPOINT" | sha256sum -c -

mkdir -p "$RUN" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another group-leaveout diagnostic owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$EXTERNAL/arc2026-cache/huggingface-datasets"
export TRANSFORMERS_CACHE="$EXTERNAL/arc2026-cache/transformers"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export WANDB_DIR="$EXTERNAL/arc2026-cache/wandb"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" \
  "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$WANDB_DIR" "$TMPDIR"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for Gt-Margin terminal marker"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA compute process present; waiting"
  sleep 30
done

if ! test -f "$RUN/GROUP_LEAVEOUT_QUALITY_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u scripts/analyze_drm_group_leaveout_quality.py \
      --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$CHECKPOINT" \
      --expected-checkpoint-sha256 "$CHECKPOINT_SHA256" \
      --data-path "$DATA" \
      --output-dir "$RUN" \
      --prompt-batch-size 4 \
      --prompts 32 \
      --selection-fractions 0.10 0.25 \
      --drafts-per-prompt 2 \
      --token-temperature 0.05 \
      --position-temperature 1.0 \
      --block-size 5 \
      --group-chunk-size 4 \
      --holdout-fraction 0.20 \
      --minimum-auc-gap 0.02 \
      --minimum-precision-gap 0.05 \
      --minimum-candidate-cells 200 \
      --seed 826102
fi

test -s "$RUN/summary.json"
echo "[$(date -Is)] group-leaveout support-only diagnostic complete"
