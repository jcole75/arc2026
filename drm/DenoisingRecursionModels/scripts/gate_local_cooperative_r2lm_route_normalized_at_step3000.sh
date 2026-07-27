#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
TRAIN_SESSION="${DRM_TRAIN_SESSION:-r2lm_routenormmargin_20260722}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_group_capacity_balanced_centered_route_normalized_margin_tournament6k_20260722}"
CHECKPOINT="${DRM_CHECKPOINT:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_3000}"
RECOVERY="${DRM_RECOVERY:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/training_state_step_3000.pt}"
LOG_PATH="${DRM_GATE_LOG:-$ROOT_DIR/results/$GROUP_ID/step3000_gate.log}"

mkdir -p "$(dirname "$LOG_PATH")"
exec > >(tee -a "$LOG_PATH") 2>&1
echo "[route-normalized-gate] $(date -Is) waiting for step 3000"
while [[ ! -s "$CHECKPOINT" || ! -s "$RECOVERY" ]]; do
  sleep 5
done

echo "[route-normalized-gate] $(date -Is) pausing training session=$TRAIN_SESSION"
if tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; then
  tmux send-keys -t "$TRAIN_SESSION" C-c
fi
while tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; do
  sleep 2
done

echo "[route-normalized-gate] $(date -Is) launching AIRV-8 policy diagnostic"
env \
  DRM_GROUP_ID="$GROUP_ID" \
  DRM_CHECKPOINT="$CHECKPOINT" \
  DRM_CONFIG_NAME=cfg_local_arc1_easy_support_w256_cooperative_r2lm_group_capacity_balanced_centered_margin_tournament_eval \
  DRM_CHECKPOINT_STEP=3000 \
  DRM_VIEWS_PER_TASK=8 \
  DRM_DATA_PATH="$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1" \
  DRM_WANDB_RUN_NAME=cooperative-r2lm-w256-group-capacity-balanced-centered-route-normalized-margin-tournament-arc1easy-6k \
  DRM_WANDB_RUN_ID=coopr2lmgcapbalcentroutenormmarginw256arc1easy6k20260722 \
  DRM_WANDB_LOG_STEP_BASE=7200 \
  "$ROOT_DIR/scripts/run_local_cooperative_r2lm_capacity_step3000_diagnostics.sh"

echo "[route-normalized-gate] $(date -Is) diagnostic complete"
