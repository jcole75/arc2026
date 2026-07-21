#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
HOLD_FILE="${HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
WAIT_INTERVAL="${WAIT_INTERVAL:-30}"
QUEUE_STAMP="${QUEUE_STAMP:-20260717_diffmap_exclusive_$(date +%H%M%S)}"
WATCHER_PATTERN="scripts/watch_t5gemma2_longmix_gh200_arc2.py"
PAUSED_PIDS=()

cd "$ROOT_DIR"

gpu_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d'
}

resume_watchers() {
  local pid
  for pid in "${PAUSED_PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -CONT "$pid"
      printf '[%s] Resumed T5Gemma watcher PID %s.\n' "$(date -Is)" "$pid"
    fi
  done
}
trap resume_watchers EXIT INT TERM

while true; do
  mapfile -t active_gpu_pids < <(gpu_pids)
  if ((${#active_gpu_pids[@]})); then
    printf '[%s] GPU busy with PIDs: %s; waiting.\n' \
      "$(date -Is)" "${active_gpu_pids[*]}"
    sleep "$WAIT_INTERVAL"
    continue
  fi
  if [[ -e "$HOLD_FILE" ]]; then
    printf '[%s] GPU is free but shared hold remains; waiting: %s\n' \
      "$(date -Is)" "$HOLD_FILE"
    sleep "$WAIT_INTERVAL"
    continue
  fi

  mapfile -t watcher_pids < <(pgrep -f "$WATCHER_PATTERN" || true)
  PAUSED_PIDS=()
  for pid in "${watcher_pids[@]}"; do
    [[ "$pid" -eq "$$" ]] && continue
    kill -STOP "$pid"
    PAUSED_PIDS+=("$pid")
    printf '[%s] Paused T5Gemma watcher PID %s for exclusive CodeT5 run.\n' \
      "$(date -Is)" "$pid"
  done

  mapfile -t active_gpu_pids < <(gpu_pids)
  if ((${#active_gpu_pids[@]})) || [[ -e "$HOLD_FILE" ]]; then
    printf '[%s] Lost the exclusive-window race; resuming watcher and retrying.\n' \
      "$(date -Is)"
    resume_watchers
    PAUSED_PIDS=()
    sleep "$WAIT_INTERVAL"
    continue
  fi
  break
done

env \
  SWEEP_STAMP="$QUEUE_STAMP" \
  SWEEP_CASES=diffmap \
  bash scripts/run_codet5_arc2_holdout30_component_sweep_20000_10000_20260716.sh
