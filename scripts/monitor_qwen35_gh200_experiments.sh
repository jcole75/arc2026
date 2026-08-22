#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${QWEN35_ROOT:-/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train}"
MONITOR="${QWEN35_MONITOR_ROOT:-$ROOT/runs/gh200_monitor_20260820}"
DEADLINE_EPOCH="${QWEN35_MONITOR_DEADLINE_EPOCH:-1787223797}"
INTERVAL="${QWEN35_MONITOR_INTERVAL_SECONDS:-60}"

mkdir -p "$MONITOR"
exec 9>"$MONITOR/monitor.lock"
flock -n 9 || exit 0
STATUS="$MONITOR/status.tsv"
EVENTS="$MONITOR/events.log"
if [[ ! -s "$STATUS" ]]; then
  printf 'timestamp\tgpu_pid\tmemory_mib\tutilization_pct\tpower_w\tactive_run\tprogress\n' >"$STATUS"
fi
printf '[%s] monitor started deadline_epoch=%s interval=%ss\n' "$(date -Is)" "$DEADLINE_EPOCH" "$INTERVAL" >>"$EVENTS"

previous_pid=""
idle_samples=0
while (( $(date +%s) < DEADLINE_EPOCH )); do
  gpu_pid="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' | head -n 1 || true)"
  gpu="$(nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  IFS=',' read -r memory utilization power <<<"$gpu"
  memory="${memory//[[:space:]]/}"
  utilization="${utilization//[[:space:]]/}"
  power="${power//[[:space:]]/}"
  active_run=""
  progress=""
  if [[ -n "$gpu_pid" && -r "/proc/$gpu_pid/cmdline" ]]; then
    cmdline="$(tr '\0' ' ' <"/proc/$gpu_pid/cmdline")"
    active_run="$(sed -n 's#.*--output-dir \([^ ]*\)/adapter .*#\1#p' <<<"$cmdline")"
    if [[ -n "$active_run" && -s "$active_run/run.log" ]]; then
      progress="$(grep -E '\[(base-dev|base-holdout30|sft-dev|sft-holdout30)\]|epoch=[0-9]+/' "$active_run/run.log" | tail -n 1 || true)"
    fi
    idle_samples=0
  else
    idle_samples=$((idle_samples + 1))
  fi
  progress="${progress//$'\t'/ }"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$gpu_pid" "$memory" "$utilization" "$power" "$active_run" "$progress" >>"$STATUS"
  if [[ "$gpu_pid" != "$previous_pid" ]]; then
    printf '[%s] gpu_pid transition old=%s new=%s active_run=%s\n' \
      "$(date -Is)" "$previous_pid" "$gpu_pid" "$active_run" >>"$EVENTS"
    previous_pid="$gpu_pid"
  fi
  if (( idle_samples == 2 )); then
    printf '[%s] ALERT gpu idle for two consecutive samples\n' "$(date -Is)" >>"$EVENTS"
  fi
  sleep "$INTERVAL"
done
printf '[%s] monitor reached deadline\n' "$(date -Is)" >>"$EVENTS"
touch "$MONITOR/COMPLETE"
