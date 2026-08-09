#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
SESSION="${DRM_CONTROL_SESSION:-drm_long_control}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/drm_w1280_c4_long_2week_20260721/control}"
CHECKPOINT="$CHECKPOINT_DIR/step_75000"
RUN_ID="drm_w1280_c4_long_2week_20260721_control"
NEW_CONFIG="cfg_pretrain_support_idfree_w1280_c4_long_lr6e5"
LOG_ROOT="$REMOTE_BASE/runs/drm_w1280_c4_long_2week_20260721/control"
LOG_FILE="$LOG_ROOT/lr_switch_at_75k.log"

mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date -Is)] waiting for atomic step-75000 checkpoint: $CHECKPOINT"
until [[ -s "$CHECKPOINT" ]]; do sleep 30; done
echo "[$(date -Is)] checkpoint ready; stopping the original-LR trainer"

tmux send-keys -t "$SESSION" C-c 2>/dev/null || true
for _ in $(seq 1 60); do
  if ! ps -eo args | grep -E '[p]ython.*pretrain.py' | grep -Fq "run_name=$RUN_ID"; then
    break
  fi
  sleep 1
done
tmux kill-session -t "$SESSION" 2>/dev/null || true

mapfile -t stale_pids < <(
  ps -eo pid=,comm=,args= | awk -v run="run_name=$RUN_ID" \
    '$2 ~ /^python/ && index($0, run) {print $1}'
)
if (( ${#stale_pids[@]} > 0 )); then
  echo "[$(date -Is)] terminating stale trainer pids: ${stale_pids[*]}"
  kill -TERM "${stale_pids[@]}" 2>/dev/null || true
fi

for _ in $(seq 1 60); do
  if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
    break
  fi
  sleep 1
done
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  echo "GPU did not become idle after the step-75k handoff" >&2
  exit 1
fi

echo "[$(date -Is)] resuming step 75000 with config=$NEW_CONFIG"
tmux new-session -d -s "$SESSION" \
  "cd $ROOT_DIR && env DRM_CONFIG_NAME=$NEW_CONFIG bash scripts/run_long_pretrain_control_orchestrator.sh"
sleep 3
tmux has-session -t "$SESSION"
tmux capture-pane -pt "$SESSION" -S -30
echo "[$(date -Is)] lower-LR control continuation launched"
