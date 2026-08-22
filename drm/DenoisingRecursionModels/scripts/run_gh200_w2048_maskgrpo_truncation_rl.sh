#!/usr/bin/env bash
set -euo pipefail

# ARC-grid adaptation of MaskGRPO's visual importance-estimator truncation.
# This remains a bounded, one-policy-epoch UDM-GRPO arm; it changes only the
# forward-reconstruction states from mask ratios approximately [0.5, 1] to
# scheduler states whose mask ratio is at least 0.8.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_maskgrpo_truncation_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_maskgrpo_truncation_rl_20260810}"
PREDECESSOR="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_step1600k_signal_rich_ttt_20260810/SIGNAL_RICH_TTT_COMPLETE}"
CONTROL_RUN="${DRM_UDM_CONTROL_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_grpo_rl_20260809}"

mkdir -p "$RUN_ROOT"
while ! test -f "$PREDECESSOR"; do
  echo "[$(date -Is)] waiting for signal-rich TTT predecessor: $PREDECESSOR"
  sleep 60
done

test -s "$CONTROL_RUN/winner.json" || {
  echo "missing matched high-noise UDM control: $CONTROL_RUN/winner.json" >&2
  exit 1
}

exec env \
  DRM_BASE="$BASE" \
  DRM_ROOT="$ROOT" \
  DRM_RUN_ROOT="$RUN_ROOT" \
  DRM_WAIT_MARKER="$PREDECESSOR" \
  DRM_UDM_CONTROL_RUN="$CONTROL_RUN" \
  DRM_UDM_TIMESTEP_REGION=very_high_noise \
  DRM_UDM_ARM_LABEL=udm_grpo_maskratio80_3 \
  DRM_UDM_COMPLETE_MARKER=MASKGRPO_TRUNCATION_RL_COMPLETE \
  bash "$ROOT/scripts/run_gh200_w2048_udm_grpo_rl.sh"
