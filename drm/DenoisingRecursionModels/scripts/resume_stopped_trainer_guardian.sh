#!/usr/bin/env bash
set -u

# Detached fail-safe for watch_checkpoint_evals.sh. If the owning watcher dies,
# or holds the trainer longer than its lease, stop the evaluator first and then
# resume the exact trainer process that the watcher paused.

LEASE_FILE="${1:?lease file}"
WATCHER_PID="${2:?watcher pid}"
WATCHER_START="${3:?watcher start time}"
TRAINER_PID="${4:?trainer pid}"
TRAINER_START="${5:?trainer start time}"
MAX_SECONDS="${6:?maximum lease seconds}"
POLL_SECONDS="${7:-5}"
LOG_FILE="${8:-${LEASE_FILE}.guardian.log}"
PROC_ROOT="${DRM_PROC_ROOT:-/proc}"

# Linux process identity is /proc/$pid/stat field 22 (starttime).
proc_starttime() {
  local pid="${1:-}"
  [[ -n "$pid" && -r "$PROC_ROOT/$pid/stat" ]] || return 1
  awk '{print $22}' "$PROC_ROOT/$pid/stat" 2>/dev/null
}

proc_state() {
  local pid="${1:-}"
  [[ -n "$pid" && -r "$PROC_ROOT/$pid/status" ]] || return 1
  awk '/^State:/{print $2; exit}' "$PROC_ROOT/$pid/status" 2>/dev/null
}

same_proc() {
  local pid="${1:-}" expected_start="${2:-}" actual_start
  [[ -n "$pid" && -n "$expected_start" ]] || return 1
  actual_start="$(proc_starttime "$pid")" || return 1
  [[ "$actual_start" == "$expected_start" ]]
}

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" >> "$LOG_FILE"
}

stop_evaluator() {
  local eval_file="${LEASE_FILE}.eval" eval_pid eval_start
  [[ -r "$eval_file" ]] || return 0
  read -r eval_pid eval_start < "$eval_file" || return 0
  same_proc "$eval_pid" "$eval_start" || return 0

  log "Stopping orphaned evaluator PID $eval_pid before resuming trainer"
  kill -TERM -- "-$eval_pid" 2>/dev/null || kill -TERM "$eval_pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    same_proc "$eval_pid" "$eval_start" || break
    sleep 1
  done
  if same_proc "$eval_pid" "$eval_start"; then
    kill -KILL -- "-$eval_pid" 2>/dev/null || kill -KILL "$eval_pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      same_proc "$eval_pid" "$eval_start" || break
      sleep 1
    done
  fi
  if same_proc "$eval_pid" "$eval_start"; then
    log "Evaluator PID $eval_pid survived SIGKILL; refusing concurrent trainer resume"
    return 1
  fi
}

resume_trainer() {
  local state resumed=0
  if ! same_proc "$TRAINER_PID" "$TRAINER_START"; then
    log "Trainer identity no longer matches PID $TRAINER_PID; refusing SIGCONT"
    return 2
  fi
  state="$(proc_state "$TRAINER_PID")" || true
  if [[ "$state" == T* || "$state" == t* ]]; then
    kill -CONT "$TRAINER_PID" 2>/dev/null || {
      log "Failed to SIGCONT trainer PID $TRAINER_PID"
      return 1
    }
    for _ in $(seq 1 50); do
      state="$(proc_state "$TRAINER_PID")" || true
      if [[ "$state" != T* && "$state" != t* ]]; then
        resumed=1
        break
      fi
      sleep 0.1
    done
    if [[ "$resumed" -ne 1 ]]; then
      log "Trainer PID $TRAINER_PID remained stopped after SIGCONT"
      return 1
    fi
    log "Resumed and verified trainer PID $TRAINER_PID"
  else
    log "Trainer PID $TRAINER_PID is already in state ${state:-unknown}"
  fi
}

recover_pause() {
  local resume_status
  while [[ -e "$LEASE_FILE" ]]; do
    if stop_evaluator; then
      resume_trainer
      resume_status=$?
      if [[ "$resume_status" -eq 0 ]]; then
        rm -f "$LEASE_FILE" "${LEASE_FILE}.eval"
        return 0
      fi
      if [[ "$resume_status" -eq 2 ]]; then
        # The original process is gone, so there is no longer anything this
        # lease can safely resume. Never signal a recycled PID.
        rm -f "$LEASE_FILE" "${LEASE_FILE}.eval"
        return 0
      fi
    fi
    log "Pause recovery is incomplete; retrying in ${POLL_SECONDS}s"
    sleep "$POLL_SECONDS"
  done
}

elapsed=0
while [[ -e "$LEASE_FILE" && "$elapsed" -lt "$MAX_SECONDS" ]]; do
  if ! same_proc "$WATCHER_PID" "$WATCHER_START"; then
    log "Watcher identity disappeared; invoking pause-lease recovery"
    recover_pause
    exit 0
  fi
  sleep "$POLL_SECONDS"
  elapsed=$((elapsed + POLL_SECONDS))
done

if [[ -e "$LEASE_FILE" ]]; then
  log "Pause lease exceeded ${MAX_SECONDS}s; invoking recovery"
  recover_pause
fi
