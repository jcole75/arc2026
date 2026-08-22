#!/usr/bin/env bash
set -euo pipefail

# Zero-update Progress Advantage diagnostic on an exact pre/post-RL pair.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
REFERENCE_ROOT="${DRM_REFERENCE_ROOT:-$EXTERNAL/arc2026-models/drm_w2048_ttt5k_20260808}"
BEHAVIOR_ROOT="${DRM_BEHAVIOR_ROOT:-$EXTERNAL/arc2026-models/drm_w2048_ttt5k_adamw_rl_20260808}"
REFERENCE_CONFIG="${DRM_REFERENCE_CONFIG:-$REFERENCE_ROOT/all_config.yaml}"
REFERENCE_CHECKPOINT="${DRM_REFERENCE_CHECKPOINT:-$REFERENCE_ROOT/step_5000}"
BEHAVIOR_CONFIG="${DRM_BEHAVIOR_CONFIG:-$REFERENCE_CONFIG}"
BEHAVIOR_CHECKPOINT="${DRM_BEHAVIOR_CHECKPOINT:-$BEHAVIOR_ROOT/step_125}"
BEHAVIOR_PROVENANCE="${DRM_BEHAVIOR_PROVENANCE:-$BEHAVIOR_ROOT/rl_run.json}"
DATA="${DRM_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_progress_advantage_adamw125_20260810}"
REFERENCE_SHA256=f603c5d8033712b4df3a2a5260482b157b9fedb4c2a8993efa88a185ce2b4d0b
BEHAVIOR_SHA256=64804c989304564a48ff9bb8e81bf6cd0d5f086732b453460abc25743507b7ff

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
for path in "$PY" "$REFERENCE_CONFIG" "$REFERENCE_CHECKPOINT" \
  "$BEHAVIOR_CONFIG" "$BEHAVIOR_CHECKPOINT" "$BEHAVIOR_PROVENANCE" \
  "$DATA/train/all__inputs.npy"; do
  test -s "$path" || { echo "missing progress diagnostic input: $path" >&2; exit 1; }
done
echo "$REFERENCE_SHA256  $REFERENCE_CHECKPOINT" | sha256sum -c -
echo "$BEHAVIOR_SHA256  $BEHAVIOR_CHECKPOINT" | sha256sum -c -

"$PY" - "$BEHAVIOR_PROVENANCE" <<'PY_PROVENANCE'
import json
import sys

metadata = json.load(open(sys.argv[1]))
expected_source = (
    "/lambda/nfs/east-3/arc2026-drm/runs/"
    "drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808/selected/"
    "selected_ttt10000/checkpoints/step_5000"
)
assert metadata["load_checkpoint"] == expected_source
assert metadata["optimizer"] == "adamw"
assert metadata["seed"] == 820081
assert metadata["learning_rate"] == 1e-6
assert metadata["steps"] == 200
assert metadata["group_size"] == 4
assert metadata["augmentation_views"] == 2
PY_PROVENANCE

mkdir -p "$RUN" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another progress diagnostic owns the lock"; exit 0; }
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

if ! test -f "$RUN/PROGRESS_ADVANTAGE_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u scripts/analyze_drm_progress_advantage.py \
      --behavior-config "$BEHAVIOR_CONFIG" \
      --behavior-checkpoint "$BEHAVIOR_CHECKPOINT" \
      --reference-config "$REFERENCE_CONFIG" \
      --reference-checkpoint "$REFERENCE_CHECKPOINT" \
      --expected-behavior-sha256 "$BEHAVIOR_SHA256" \
      --expected-reference-sha256 "$REFERENCE_SHA256" \
      --data-path "$DATA" \
      --output-dir "$RUN" \
      --prompt-batch-size 4 \
      --prompts 96 \
      --group-size 3 \
      --token-temperature 0.9 \
      --position-temperature 0.5 \
      --holdout-fraction 0.20 \
      --minimum-exact-auc 0.55 \
      --minimum-exact-gain 0.02 \
      --minimum-mixed-groups 10 \
      --minimum-held-out-tasks 5 \
      --bootstrap-samples 2000 \
      --bootstrap-confidence 0.90 \
      --seed 826104
fi

test -s "$RUN/summary.json"
echo "[$(date -Is)] Progress Advantage diagnostic complete"
