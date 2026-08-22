#!/usr/bin/env bash
set -euo pipefail

# Coverage-preserving control for the phasewise categorical DTM experiment.
# It keeps the exact post-TTT source frozen for all rollouts and for the
# forward KL(reference || policy) anchor. This is motivated by the rehearsal
# half of Diversity-Preserving Hybrid RL, but is intentionally described as a
# DRM adaptation rather than a paper-faithful implementation.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_frozen_source_rehearsal_rl_20260810}"
DTM_RUN="${DRM_DTM_PREDECESSOR:-$BASE/runs/drm_w2048_step1600k_ttt5k_dtm_rl_20260809}"
FINAL_RUN="${DRM_FINAL_PREDECESSOR:-$BASE/runs/drm_w2048_self_reset_suffix_diagnostic_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_frozen_source_rehearsal_rl_20260810}"

while ! test -f "$DTM_RUN/DTM_RL_COMPLETE" || \
      ! test -f "$FINAL_RUN/SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE"; do
  echo "[$(date -Is)] waiting for DTM and final serialized-queue predecessors"
  sleep 60
done

export DRM_BASE="$BASE"
export DRM_ROOT="$ROOT"
export DRM_RUN_ROOT="$RUN_ROOT"
export DRM_DTM_REFERENCE_UPDATE=frozen_source
export DRM_DTM_COMPLETE_MARKER=FROZEN_SOURCE_REHEARSAL_COMPLETE
export DRM_DTM_ARMS="h0 h05"

exec bash "$ROOT/scripts/run_gh200_w2048_dtm_rl.sh"
