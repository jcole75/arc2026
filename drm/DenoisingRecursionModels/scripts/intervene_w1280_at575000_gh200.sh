#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
WIDTH_SESSION="${DRM_W1280_SESSION:-w1280_resume_after_dense_program}"
CHECKPOINT_DIR="${DRM_W1280_CHECKPOINT_DIR:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
WIDTH_RUN_ROOT="${DRM_W1280_ACTIVE_RUN_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/queued_from550000_to1600000}"
OUTPUT_ROOT="${DRM_W1280_INTERVENTION_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/intervention_at575000_20260730}"
TARGET_STEP="${DRM_W1280_INTERVENTION_STEP:-575000}"
TOTAL_STEPS=1600000

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/.lock"
flock -n 8 || { echo "another width intervention watcher owns the lock" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_ROOT/watcher.log") 2>&1

validate_checkpoint() {
  "$PYTHON_BIN" - "$CHECKPOINT_DIR/step_$TARGET_STEP" "$TARGET_STEP" "$TOTAL_STEPS" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])
expected = int(sys.argv[2])
total = int(sys.argv[3])
if not path.is_file():
    raise SystemExit(1)
payload = torch.load(path, map_location="cpu", weights_only=False)
states = payload.get("optimizer_state_dicts")
if (
    int(payload.get("step", -1)) != expected
    or int(payload.get("total_steps", -1)) != total
    or not isinstance(states, (list, tuple))
    or not states
):
    raise SystemExit("invalid optimizer-bearing intervention checkpoint")
print(f"validated {path} optimizer_states={len(states)}")
PY
}

touch "$OUTPUT_ROOT/ARMED"
echo "[$(date -Is)] armed for optimizer-bearing step_$TARGET_STEP"
while [[ ! -e "$CHECKPOINT_DIR/step_$TARGET_STEP" ]]; do
  if ! tmux has-session -t "$WIDTH_SESSION" 2>/dev/null; then
    touch "$OUTPUT_ROOT/BLOCKED_WIDTH_EXITED_BEFORE_CHECKPOINT"
    echo "width session exited before step_$TARGET_STEP" >&2
    exit 1
  fi
  sleep 30
done
if ! validate_checkpoint; then
  touch "$OUTPUT_ROOT/BLOCKED_INVALID_CHECKPOINT"
  echo "step_$TARGET_STEP exists but failed optimizer validation" >&2
  exit 1
fi

tmux has-session -t "$WIDTH_SESSION" 2>/dev/null || {
  touch "$OUTPUT_ROOT/BLOCKED_WIDTH_SESSION_MISSING"
  exit 1
}
pane_command="$(tmux display-message -p -t "$WIDTH_SESSION:0.0" '#{pane_current_command}')"
[[ "$pane_command" == bash ]] || {
  touch "$OUTPUT_ROOT/BLOCKED_UNEXPECTED_PANE_COMMAND"
  echo "unexpected width pane command=$pane_command" >&2
  exit 1
}

echo "[$(date -Is)] checkpoint valid; requesting graceful interrupt"
tmux send-keys -t "$WIDTH_SESSION:0.0" C-c
for _ in $(seq 1 90); do
  if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
    grep -q '[0-9]'; then
    break
  fi
  sleep 2
done
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
  grep -q '[0-9]'; then
  touch "$OUTPUT_ROOT/BLOCKED_GPU_DID_NOT_EXIT"
  echo "GPU workload did not exit after graceful interrupt; refusing force kill" >&2
  exit 1
fi

# Remove the retry orchestrator only after its GPU child has exited, so it
# cannot restart from 575k while the experiment waiter is taking ownership.
tmux kill-session -t "$WIDTH_SESSION" 2>/dev/null || true
validate_checkpoint
touch "$WIDTH_RUN_ROOT/INTENTIONALLY_PAUSED_AT_575000"
touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] width-1280 paused safely at step_$TARGET_STEP"
