#!/usr/bin/env bash
set -euo pipefail

# Wait for the untied c1-TTT recurrence sweep, then repeat both raw GH200
# w512 checkpoints with a shared input/label/output token matrix. Evaluate
# only inference recurrence one to isolate the weight-sharing intervention.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PREREQ_GROUP_ID="${DRM_PREREQ_GROUP_ID:-local_gh200_w512_pretrain20k_tttc1_12k_recurrence_airv32_20260720}"
PREREQ_ROOT="${DRM_PREREQ_ROOT:-$ROOT_DIR/results/$PREREQ_GROUP_ID}"
PREREQ_SESSION="${DRM_PREREQ_SESSION:-drm_local_w512_tttc1_20260720}"
GROUP_ID="${DRM_GROUP_ID:-local_gh200_w512_pretrain20k_tttc1_token_tied_airv1_20260720}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"

mkdir -p "$GROUP_ROOT"
exec > >(tee -a "$GROUP_ROOT/queue.log") 2>&1

echo "[token-sharing-queue] $(date -Is) waiting_for=$PREREQ_ROOT/done"
while [[ ! -f "$PREREQ_ROOT/done" ]]; do
  if ! tmux has-session -t "$PREREQ_SESSION" 2>/dev/null; then
    echo "[token-sharing-queue] prerequisite stopped without a done marker" >&2
    exit 1
  fi
  sleep 30
done

echo "[token-sharing-queue] $(date -Is) prerequisite complete; starting $GROUP_ID"
exec env \
  DRM_GROUP_ID="$GROUP_ID" \
  DRM_GROUP_ROOT="$GROUP_ROOT" \
  DRM_TTT_RECURRENCES=1 \
  DRM_TOKEN_WEIGHT_SHARING=input_label_output \
  DRM_INFERENCE_RECURRENCES=1 \
  DRM_EVAL_NATIVE_FIRST=0 \
  bash "$ROOT_DIR/scripts/run_local_gh200_w512_pretrained_ttt_recurrence_sweep.sh"
