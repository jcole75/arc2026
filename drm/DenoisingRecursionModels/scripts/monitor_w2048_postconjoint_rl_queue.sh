#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_step1600k_ttt5k_rl_20260808}"
RUNS="$BASE/runs"
LOGS="$BASE/run_logs"

mkdir -p "$LOGS"

ensure_session() {
  local marker="$1" session="$2" launcher="$3" log="$4"
  if test -f "$marker" || tmux has-session -t "$session" 2>/dev/null; then
    return
  fi
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && while true; do bash 'scripts/$launcher' && exit 0; rc=\$?; echo [\$(date -Is)] watchdog_restart rc=\$rc script='scripts/$launcher'; sleep 300; done >> '$log' 2>&1"
  echo "[$(date -Is)] relaunched session=$session launcher=$launcher"
}

SUMMARY_MARKER="$RUNS/drm_w2048_step1600k_ttt5k_rl_queue_summary_20260809/RL_QUEUE_SUMMARY_COMPLETE"
while ! test -f "$SUMMARY_MARKER"; do
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_denoising_progress_rl_20260809/DENOISING_PROGRESS_RL_COMPLETE" \
    drm_w2048_denoising_progress_rl_20260809 \
    run_gh200_w2048_denoising_progress_rl.sh \
    "$LOGS/drm_w2048_denoising_progress_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_entropy_boundary_rl_20260809/ENTROPY_BOUNDARY_RL_COMPLETE" \
    drm_w2048_entropy_boundary_rl_20260809 \
    run_gh200_w2048_entropy_boundary_rl.sh \
    "$LOGS/drm_w2048_entropy_boundary_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_trajectory_delta_rl_20260809/TRAJECTORY_DELTA_RL_COMPLETE" \
    drm_w2048_trajectory_delta_rl_20260809 \
    run_gh200_w2048_trajectory_delta_rl.sh \
    "$LOGS/drm_w2048_trajectory_delta_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_gspo4_rl_20260809/GSPO4_RL_COMPLETE" \
    drm_w2048_gspo4_rl_20260809 \
    run_gh200_w2048_gspo4_rl.sh \
    "$LOGS/drm_w2048_gspo4_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_path_critic_rl_20260809/PATH_CRITIC_RL_COMPLETE" \
    drm_w2048_path_critic_rl_20260809 \
    run_gh200_w2048_path_critic_rl.sh \
    "$LOGS/drm_w2048_path_critic_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_gspo12_rl_20260809/GSPO12_DECISION_COMPLETE" \
    drm_w2048_gspo12_rl_20260809 \
    run_gh200_w2048_gspo12_confirmation.sh \
    "$LOGS/drm_w2048_gspo12_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_gdsd_tlc_rl_20260809/GDSD_TLC_RL_COMPLETE" \
    drm_w2048_gdsd_tlc_rl_20260809 \
    run_gh200_w2048_gdsd_tlc_rl.sh \
    "$LOGS/drm_w2048_gdsd_tlc_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_egspo_sa_rl_20260809/EGSPO_SA_DECISION_COMPLETE" \
    drm_w2048_egspo_sa_rl_20260809 \
    run_gh200_w2048_egspo_sa_rl.sh \
    "$LOGS/drm_w2048_egspo_sa_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_pairwise_dpo_rl_20260809/PAIRWISE_DPO_RL_COMPLETE" \
    drm_w2048_pairwise_dpo_rl_20260809 \
    run_gh200_w2048_pairwise_dpo_rl.sh \
    "$LOGS/drm_w2048_pairwise_dpo_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_trafl_rl_20260809/TRAFL_RL_COMPLETE" \
    drm_w2048_trafl_rl_20260809 \
    run_gh200_w2048_trafl_rl.sh \
    "$LOGS/drm_w2048_trafl_rl_20260809.log"
  ensure_session \
    "$RUNS/drm_w2048_step1600k_ttt5k_rspo_rl_20260809/RSPO_RL_COMPLETE" \
    drm_w2048_rspo_rl_20260809 \
    run_gh200_w2048_rspo_rl.sh \
    "$LOGS/drm_w2048_rspo_rl_20260809.log"
  ensure_session \
    "$SUMMARY_MARKER" \
    drm_w2048_rl_consolidation_20260809 \
    run_gh200_w2048_rl_consolidation.sh \
    "$LOGS/drm_w2048_rl_consolidation_20260809.log"
  sleep 60
done

echo "[$(date -Is)] RL queue summary complete; monitor exiting"
