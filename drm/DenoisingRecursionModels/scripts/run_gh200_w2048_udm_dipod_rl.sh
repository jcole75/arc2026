#!/usr/bin/env bash
set -euo pipefail

# Matched stabilization arm for the queued UDM-GRPO experiment.  DiPOD adds
# an unweighted on-policy denoising ELBO on the same sampled final grids.  It
# is serialized after the revocable-scheduler study so it cannot compete for
# the single GH200 or alter any prespecified predecessor.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
export DRM_ROOT="${DRM_ROOT:-$BASE/repo_w2048_udm_dipod_20260809}"
export DRM_RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_dipod_rl_20260809}"
export DRM_WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_step1600k_ttt5k_revocable_scheduler_rl_20260809/REVOCABLE_SCHEDULER_RL_COMPLETE}"
export DRM_ON_POLICY_ELBO_COEF="${DRM_ON_POLICY_ELBO_COEF:-0.05}"
export DRM_ON_POLICY_ELBO_MASK_SAMPLES="${DRM_ON_POLICY_ELBO_MASK_SAMPLES:-3}"
export DRM_ON_POLICY_ELBO_TIMESTEP_REGION="${DRM_ON_POLICY_ELBO_TIMESTEP_REGION:-uniform}"
export DRM_UDM_ARM_LABEL="${DRM_UDM_ARM_LABEL:-udm_grpo_dipod_beta005_uniform3}"
export DRM_UDM_COMPLETE_MARKER="${DRM_UDM_COMPLETE_MARKER:-UDM_DIPOD_RL_COMPLETE}"

exec bash "$DRM_ROOT/scripts/run_gh200_w2048_udm_grpo_rl.sh"
