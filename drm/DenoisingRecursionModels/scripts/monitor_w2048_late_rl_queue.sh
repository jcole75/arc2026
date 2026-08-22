#!/usr/bin/env bash
set -euo pipefail

# Restart protection for the serialized late-stage DRM RL queue.  The monitor
# itself never launches a GPU process unless a queued stage has lost its tmux
# session before writing its terminal marker.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
RUNS="$BASE/runs"
LOGS="$BASE/run_logs"
POLL_SECONDS="${DRM_MONITOR_POLL_SECONDS:-60}"
RESTART_SECONDS="${DRM_MONITOR_RESTART_SECONDS:-300}"

mkdir -p "$LOGS"

is_done() {
  local marker="$1" alternate="${2:-}"
  test -f "$marker" || { [[ -n "$alternate" ]] && test -f "$alternate"; }
}

ensure_session() {
  local root="$1" marker="$2" alternate="$3" session="$4" launcher="$5" log="$6"
  if is_done "$marker" "$alternate" || tmux has-session -t "$session" 2>/dev/null; then
    return
  fi
  if ! test -f "$root/scripts/$launcher"; then
    echo "[$(date -Is)] missing launcher; refusing restart root=$root launcher=$launcher" >&2
    return 1
  fi
  tmux new-session -d -s "$session" \
    "cd '$root' && while true; do bash 'scripts/$launcher' && exit 0; rc=\$?; echo [\$(date -Is)] watchdog_restart rc=\$rc script='scripts/$launcher'; sleep '$RESTART_SECONDS'; done >> '$log' 2>&1"
  echo "[$(date -Is)] relaunched session=$session launcher=$launcher"
}

ROW_ROOT="$BASE/repo_w2048_row_aligned_grpo_20260809"
TREE_ROOT="$BASE/repo_w2048_tree_tmpo_20260809"
DISPO_ROOT="$BASE/repo_w2048_dispo_20260809"
CTRL_ROOT="$BASE/repo_w2048_ctrl_subsample_20260809"
UDM_ROOT="$BASE/repo_w2048_udm_grpo_20260809"
CT_ROOT="$BASE/repo_w2048_continuous_time_rtg_20260809"
DGA_ROOT="$BASE/repo_w2048_dga_rl_20260809"

ROW_MARKER="$RUNS/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809/ROW_ALIGNED_GRPO_COMPLETE"
TREE_MARKER="$RUNS/drm_w2048_step1600k_ttt5k_tree_tmpo_rl_20260809/TREE_TMPO_RL_COMPLETE"
DISPO_MARKER="$RUNS/drm_w2048_step1600k_ttt5k_dispo_rl_20260809/DISPO_RL_COMPLETE"
CTRL_MARKER="$RUNS/drm_w2048_step1600k_ttt5k_ctrl_subsample_rl_20260809/CTRL_SUBSAMPLE_RL_COMPLETE"
UDM_MARKER="$RUNS/drm_w2048_step1600k_ttt5k_udm_grpo_rl_20260809/UDM_GRPO_RL_COMPLETE"
CT_RUN="$RUNS/drm_w2048_step1600k_ttt5k_continuous_time_rtg_rl_20260809"
CT_MARKER="$CT_RUN/CONTINUOUS_TIME_RTG_RL_COMPLETE"
CT_SKIPPED="$CT_RUN/CONTINUOUS_TIME_RTG_SKIPPED"
DGA_RUN="$RUNS/drm_w2048_step1600k_ttt5k_dga_rl_20260809"
DGA_MARKER="$DGA_RUN/DGA_RL_COMPLETE"

while ! is_done "$DGA_MARKER"; do
  ensure_session "$ROW_ROOT" "$ROW_MARKER" "" \
    drm_w2048_row_aligned_grpo_20260809 \
    run_gh200_w2048_row_aligned_grpo.sh \
    "$LOGS/drm_w2048_row_aligned_grpo_20260809.log"
  ensure_session "$TREE_ROOT" "$TREE_MARKER" "" \
    drm_w2048_tree_tmpo_rl_20260809 \
    run_gh200_w2048_tree_tmpo_rl.sh \
    "$LOGS/drm_w2048_tree_tmpo_rl_20260809.log"
  ensure_session "$DISPO_ROOT" "$DISPO_MARKER" "" \
    drm_w2048_dispo_rl_20260809 \
    run_gh200_w2048_dispo_rl.sh \
    "$LOGS/drm_w2048_dispo_rl_20260809.log"
  ensure_session "$CTRL_ROOT" "$CTRL_MARKER" "" \
    drm_w2048_ctrl_subsample_rl_20260809 \
    run_gh200_w2048_ctrl_boundary_subsample_rl.sh \
    "$LOGS/drm_w2048_ctrl_subsample_rl_20260809.log"
  ensure_session "$UDM_ROOT" "$UDM_MARKER" "" \
    drm_w2048_udm_grpo_rl_20260809 \
    run_gh200_w2048_udm_grpo_rl.sh \
    "$LOGS/drm_w2048_udm_grpo_rl_20260809.log"
  ensure_session "$CT_ROOT" "$CT_MARKER" "$CT_SKIPPED" \
    drm_w2048_continuous_time_rtg_rl_20260809 \
    run_gh200_w2048_continuous_time_rtg_rl.sh \
    "$LOGS/drm_w2048_continuous_time_rtg_rl_20260809.log"
  ensure_session "$DGA_ROOT" "$DGA_MARKER" "" \
    drm_w2048_dga_rl_20260809 \
    run_gh200_w2048_dga_rl.sh \
    "$LOGS/drm_w2048_dga_rl_20260809.log"
  sleep "$POLL_SECONDS"
done

echo "[$(date -Is)] late RL queue reached DGA terminal marker; monitor exiting"
