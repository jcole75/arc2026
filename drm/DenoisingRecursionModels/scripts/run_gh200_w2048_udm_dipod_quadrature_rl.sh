#!/usr/bin/env bash
set -euo pipefail

# Matched variance-reduction follow-up for UDM+DiPOD. The reward objective,
# rollouts, optimizer, and three stochastic corruption masks are unchanged;
# only the ELBO term's three random timesteps become three Gauss-Legendre
# quadrature nodes over the full diffusion interval.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
export DRM_ROOT="${DRM_ROOT:-$BASE/repo_w2048_udm_dipod_quadrature_20260809}"
export DRM_RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_dipod_quadrature_rl_20260809}"
export DRM_WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_step1600k_ttt5k_udm_dipod_rl_20260809/UDM_DIPOD_RL_COMPLETE}"
export DRM_ON_POLICY_ELBO_COEF="${DRM_ON_POLICY_ELBO_COEF:-0.05}"
export DRM_ON_POLICY_ELBO_MASK_SAMPLES="${DRM_ON_POLICY_ELBO_MASK_SAMPLES:-3}"
export DRM_ON_POLICY_ELBO_TIMESTEP_REGION="${DRM_ON_POLICY_ELBO_TIMESTEP_REGION:-quadrature_uniform}"
export DRM_UDM_ARM_LABEL="${DRM_UDM_ARM_LABEL:-udm_grpo_dipod_beta005_gl3}"
export DRM_UDM_COMPLETE_MARKER="${DRM_UDM_COMPLETE_MARKER:-UDM_DIPOD_QUADRATURE_RL_COMPLETE}"

while ! test -f "$DRM_WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for ordinary UDM+DiPOD: $DRM_WAIT_MARKER"
  sleep 60
done

# Fail closed unless the completed control used the same trainer and the
# prespecified uniform-time DiPOD settings. The generic launcher records the
# quadrature treatment's corresponding manifest after this check.
control_manifest="$BASE/runs/drm_w2048_step1600k_ttt5k_udm_dipod_rl_20260809/manifest.txt"
test -s "$control_manifest"
control_trainer_sha="$(awk -F= '$1=="train_drm_rl_sha256" {print $2}' "$control_manifest")"
treatment_trainer_sha="$(sha256sum "$DRM_ROOT/train_drm_rl.py" | awk '{print $1}')"
test -n "$control_trainer_sha"
test "$control_trainer_sha" = "$treatment_trainer_sha"
grep -Fx 'on_policy_elbo_coefficient=0.05' "$control_manifest" >/dev/null
grep -Fx 'on_policy_elbo_mask_samples=3' "$control_manifest" >/dev/null
grep -Fx 'on_policy_elbo_timestep_region=uniform' "$control_manifest" >/dev/null

exec bash "$DRM_ROOT/scripts/run_gh200_w2048_udm_grpo_rl.sh"
