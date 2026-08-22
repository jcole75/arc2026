#!/usr/bin/env bash
set -Eeuo pipefail

# Zero-update support-only signal screen for the AGDO-inspired DRM diagnostic.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_exact_action_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_CONFIG="${DRM_SOURCE_CONFIG:-$BASE/runs/drm_w2048_dev50_short_horizon_ema_20260812/checkpoints/all_config.yaml}"
DATA="${DRM_DATA:-$BASE/data/adaptive_support_leave_one_out_dev50_aug0_seed20260811}"
CHECKPOINT="${DRM_CHECKPOINT:?set DRM_CHECKPOINT}"
CHECKPOINT_SHA256="${DRM_CHECKPOINT_SHA256:?set DRM_CHECKPOINT_SHA256}"
RUN="${DRM_RUN_ROOT:?set DRM_RUN_ROOT}"
PROMPTS="${DRM_PROMPTS:-16}"
BATCH="${DRM_PROMPT_BATCH_SIZE:-4}"
SEED="${DRM_DIAGNOSTIC_SEED:-820248}"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"; flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
blocked() { local status=$?; trap - ERR INT TERM; printf 'status=%s\n' "$status" > "$RUN/BLOCKED"; exit "$status"; }
trap blocked ERR INT TERM
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

bash -n scripts/run_gh200_w2048_attention_commitment_diagnostic.sh
"$PY" -m py_compile scripts/analyze_drm_attention_commitment.py models/attention_diagnostics.py
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_attention_diagnostics.py \
  tests/test_analyze_drm_attention_commitment.py \
  tests/test_dense_grid_rope.py
test -s "$CHECKPOINT" && test -s "$SOURCE_CONFIG"
test -d "$DATA/train"

env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u \
  scripts/analyze_drm_attention_commitment.py \
  --source-config "$SOURCE_CONFIG" \
  --load-checkpoint "$CHECKPOINT" \
  --expected-checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --data-path "$DATA" --output-dir "$RUN" \
  --prompt-batch-size "$BATCH" --prompts "$PROMPTS" \
  --query-chunk-size 64 --seed "$SEED"

test -s "$RUN/summary.json"
test -f "$RUN/ATTENTION_COMMITMENT_DIAGNOSTIC_COMPLETE"
rm -f "$RUN/BLOCKED"
echo "[$(date -Is)] attention commitment diagnostic complete"
