#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
HEADTOHEAD_SESSION="${DRM_W2048_CANDIDATE_SESSION:-w2048_edit_elastic_headtohead}"
HEADTOHEAD_ROOT="${DRM_W2048_CANDIDATE_RUN_ROOT:-$REMOTE_BASE/runs/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801}"
QUEUE_SCRIPT="$REMOTE_BASE/repo_dense_spatial_shape_20260729/scripts/queue_w1280_resume_after_dense_program_gh200.sh"
WIDTH_RUN_ROOT="${DRM_W1280_POST_HEADTOHEAD_RUN_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/queued_from600000_to1600000_after_w2048_headtohead}"
WIDTH_RUN_ID="${DRM_W1280_POST_HEADTOHEAD_RUN_ID:-drm_w1280_eos1_switchback_from600000_to1600000_after_w2048_headtohead}"

while tmux has-session -t "$HEADTOHEAD_SESSION" 2>/dev/null; do sleep 60; done
if [[ ! -e "$HEADTOHEAD_ROOT/COMPLETE" && ! -e "$HEADTOHEAD_ROOT/BLOCKED" ]]; then
  echo "candidate session ended without terminal artifact; refusing ambiguous handoff" >&2
  exit 1
fi

# A failed candidate is preserved, but it must not leave GH200A idle.
exec env \
  DRM_W1280_PREDECESSOR_SESSION="$HEADTOHEAD_SESSION" \
  DRM_W1280_START_STEP=600000 \
  DRM_W1280_RUN_ROOT="$WIDTH_RUN_ROOT" \
  DRM_W1280_RUN_ID="$WIDTH_RUN_ID" \
  DRM_W1280_CODE_ROOT="$REMOTE_BASE/repo" \
  DRM_W1280_CHECKPOINT_DIR="$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints" \
  DRM_W1280_BATCH_SIZE=128 DRM_W1280_TARGET_STEP=1600000 DRM_W1280_TOTAL_STEPS=1600000 \
  bash "$QUEUE_SCRIPT"
