#!/usr/bin/env bash
set -Eeuo pipefail

# This script is the GH200A candidate session from the moment it is queued: it
# holds the predecessor identity while waiting for the protected width-1280
# step_600000, pauses that run only after validating optimizer state, and then
# execs the width-2048 candidate runner.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_w2048_edit_elastic_headtohead_20260801}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
WIDTH_SESSION="${DRM_W1280_SESSION:-w1280_resume_after_elastic_anytime}"
WIDTH_CHECKPOINT_DIR="${DRM_W1280_CHECKPOINT_DIR:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
WIDTH_ACTIVE_ROOT="${DRM_W1280_ACTIVE_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/queued_from575000_to1600000_after_w1280_holdout30_factorial}"
INTERVENTION_STEP="${DRM_W1280_INTERVENTION_STEP:-600000}"
TOTAL_STEPS=1600000
SOURCE_2048_STEP="${DRM_W2048_SOURCE_STEP:-900000}"
SOURCE_2048="${DRM_W2048_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_${SOURCE_2048_STEP}}"
OUTPUT_ROOT="${DRM_W1280_INTERVENTION_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/intervention_at600000_for_w2048_headtohead_20260801}"
CANDIDATE_ROOT="${DRM_W2048_CANDIDATE_RUN_ROOT:-$REMOTE_BASE/runs/drm_w2048_edit_elastic_anchored_headtohead_from${SOURCE_2048_STEP}_20260801}"

mkdir -p "$OUTPUT_ROOT" "$CANDIDATE_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/watcher.log") 2>&1

mark_blocked() {
  local status=$?
  printf 'status=%s time=%s stage=intervention\n' "$status" "$(date -Is)" >"$CANDIDATE_ROOT/BLOCKED"
  echo "[$(date -Is)] intervention blocked status=$status; width resume waiter may recover GH200A" >&2
  exit "$status"
}
trap mark_blocked ERR

validate() {
  "$PYTHON_BIN" - "$1" "$2" "$TOTAL_STEPS" <<'PY'
from pathlib import Path
import sys, torch
path, expected, total = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
if not path.is_file(): raise SystemExit(1)
x = torch.load(path, map_location="cpu", weights_only=False)
states = x.get("optimizer_state_dicts")
if (int(x.get("step", -1)) != expected or int(x.get("total_steps", -1)) != total
        or not isinstance(states, (list, tuple)) or not states):
    raise SystemExit(f"invalid optimizer checkpoint: {path}")
print(f"validated {path} optimizer_states={len(states)}")
PY
}

touch "$OUTPUT_ROOT/ARMED"
echo "[$(date -Is)] waiting for width-1280 step_$INTERVENTION_STEP and width-2048 step_$SOURCE_2048_STEP"
while ! validate "$WIDTH_CHECKPOINT_DIR/step_$INTERVENTION_STEP" "$INTERVENTION_STEP" >/dev/null 2>&1; do
  tmux has-session -t "$WIDTH_SESSION" 2>/dev/null || {
    touch "$OUTPUT_ROOT/BLOCKED_WIDTH_EXITED_EARLY"; exit 1;
  }
  sleep 30
done
while ! validate "$SOURCE_2048" "$SOURCE_2048_STEP" >/dev/null 2>&1; do sleep 30; done
validate "$WIDTH_CHECKPOINT_DIR/step_$INTERVENTION_STEP" "$INTERVENTION_STEP"
validate "$SOURCE_2048" "$SOURCE_2048_STEP"

echo "[$(date -Is)] requesting graceful width-1280 pause"
tmux send-keys -t "$WIDTH_SESSION:0.0" C-c
for _ in $(seq 1 120); do
  if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then break; fi
  sleep 2
done
if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  touch "$OUTPUT_ROOT/BLOCKED_GPU_DID_NOT_EXIT"
  echo "width workload did not stop cleanly" >&2
  exit 1
fi
tmux kill-session -t "$WIDTH_SESSION" 2>/dev/null || true
validate "$WIDTH_CHECKPOINT_DIR/step_$INTERVENTION_STEP" "$INTERVENTION_STEP"
touch "$WIDTH_ACTIVE_ROOT/INTENTIONALLY_PAUSED_AT_600000_FOR_W2048_HEADTOHEAD"
touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] width-1280 paused at validated step_$INTERVENTION_STEP; starting candidate"
exec bash "$ROOT_DIR/scripts/run_w2048_edit_elastic_headtohead_gh200a.sh"
