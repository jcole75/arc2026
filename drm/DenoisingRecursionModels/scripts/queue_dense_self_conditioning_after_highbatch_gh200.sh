#!/usr/bin/env bash
set -euo pipefail

# Confirm the two selected self-conditioning strengths on EMA and live weights
# from the higher-batch dense checkpoints before the next GH200 training job.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WAIT_SESSION="${DRM_SELFCOND_WAIT_SESSION:-dense_highbatch_4k}"
SOURCE_ROOT="${DRM_SELFCOND_SOURCE_ROOT:?set DRM_SELFCOND_SOURCE_ROOT}"
OUTPUT_ROOT="${DRM_SELFCOND_CONFIRM_ROOT:?set DRM_SELFCOND_CONFIRM_ROOT}"
SPECS="${DRM_SELF_CONDITIONING_SPECS:-control:0:1.0 w0125_t100:0.125:1.0 w100_t100:1.0:1.0}"

while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep 15
done

run_screen() {
  local name="$1"
  local checkpoint="$2"
  local step="$3"
  if [[ ! -s "$checkpoint" ]]; then
    echo "Missing queued self-conditioning checkpoint: $checkpoint" >&2
    return 2
  fi
  DRM_SELF_CONDITIONING_CHECKPOINT="$checkpoint" \
  DRM_SELF_CONDITIONING_OUTPUT_ROOT="$OUTPUT_ROOT/$name" \
  DRM_SELF_CONDITIONING_STEP="$step" \
  DRM_SELF_CONDITIONING_SPECS="$SPECS" \
    bash "$ROOT_DIR/scripts/run_dense_self_conditioning_screen_gh200.sh" \
      >"$OUTPUT_ROOT/$name.runner.log" 2>&1
}

milestone_state() {
  local step="$1"
  local preserved="$SOURCE_ROOT/milestones/training_state_step_${step}.pt"
  local recovery="$SOURCE_ROOT/training_state_step_${step}.pt"
  if [[ -s "$preserved" ]]; then
    printf '%s\n' "$preserved"
  else
    printf '%s\n' "$recovery"
  fi
}

mkdir -p "$OUTPUT_ROOT"
run_screen \
  step1000_ema \
  "$SOURCE_ROOT/step_1000" \
  1000
run_screen \
  step1000_live \
  "$(milestone_state 1000)" \
  1000
run_screen \
  step4000_ema \
  "$SOURCE_ROOT/step_4000" \
  4000
run_screen \
  step4000_live \
  "$(milestone_state 4000)" \
  4000
