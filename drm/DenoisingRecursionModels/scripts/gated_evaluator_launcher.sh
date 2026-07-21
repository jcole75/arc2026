#!/usr/bin/env bash
set -u

# Hold an evaluator outside CUDA until its parent has published the evaluator
# PID/start-time lease. If the parent disappears first, exit without launching.

GATE_FILE="${1:?gate file}"
WATCHER_PID="${2:?watcher pid}"
WATCHER_START="${3:?watcher start time}"
PROC_ROOT="${4:-/proc}"
shift 4
[[ "$#" -gt 0 ]] || exit 64

proc_starttime() {
  local pid="${1:-}"
  [[ -n "$pid" && -r "$PROC_ROOT/$pid/stat" ]] || return 1
  awk '{print $22}' "$PROC_ROOT/$pid/stat" 2>/dev/null
}

while [[ ! -e "$GATE_FILE" ]]; do
  current_start="$(proc_starttime "$WATCHER_PID")" || exit 125
  [[ "$current_start" == "$WATCHER_START" ]] || exit 125
  sleep 0.05
done

exec "$@"

