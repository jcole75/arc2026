#!/usr/bin/env bash
set -euo pipefail

# Evaluate selected atomic checkpoints without discarding in-memory pretraining
# progress. The sole trainer worker is SIGSTOP'ed while a smaller eval batch
# shares the GPU, then SIGCONT'ed after evaluator shutdown on every exit path.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_ID="${DRM_RUN_ID:?Set DRM_RUN_ID to the production run ID}"
REMOTE_BASE="${DRM_REMOTE_BASE:?Set DRM_REMOTE_BASE to the isolated DRM root}"
CHECKPOINT_DIR="${DRM_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/$RUN_ID}"
EVAL_DATASET="${DRM_EVAL_DATASET:-$REMOTE_BASE/data/arc_checkpoint_eval_suite}"
EVAL_OUTPUT_DIR="${DRM_EVAL_OUTPUT_DIR:-$REMOTE_BASE/runs/$RUN_ID/evals/support_ttt64_single_view}"
MILESTONES="${DRM_EVAL_MILESTONES:-10000 25000 50000 75000 100000}"
ADAPT_EPOCHS="${DRM_EVAL_ADAPT_EPOCHS:-64}"
EVAL_BATCH_SIZES="${DRM_EVAL_BATCH_SIZES:-64 32}"
POLL_SECONDS="${DRM_EVAL_POLL_SECONDS:-15}"
EVAL_TIMEOUT_SECONDS="${DRM_EVAL_TIMEOUT_SECONDS:-900}"
GUARDIAN_TIMEOUT_SECONDS="${DRM_EVAL_GUARDIAN_TIMEOUT_SECONDS:-960}"
FAILURE_RETRY_SECONDS="${DRM_EVAL_FAILURE_RETRY_SECONDS:-${DRM_EVAL_RETRY_SECONDS:-300}}"
FAILURE_RETRY_LIMIT="${DRM_EVAL_FAILURE_RETRY_LIMIT:-3}"
BATCH_RETRY_SECONDS="${DRM_EVAL_BATCH_RETRY_SECONDS:-1}"
LOCK_FILE="${DRM_EVAL_LOCK_FILE:-/tmp/drm-${RUN_ID}-checkpoint-eval.lock}"
LEASE_FILE="${DRM_EVAL_LEASE_FILE:-/tmp/drm-${RUN_ID}-checkpoint-eval.pause}"
GUARDIAN_SCRIPT="${DRM_EVAL_GUARDIAN_SCRIPT:-$ROOT_DIR/scripts/resume_stopped_trainer_guardian.sh}"
EVALUATOR_LAUNCHER="${DRM_EVAL_LAUNCHER:-$ROOT_DIR/scripts/gated_evaluator_launcher.sh}"
PROC_ROOT="${DRM_PROC_ROOT:-/proc}"

paused_pid=""
paused_start=""
evaluator_pid=""
evaluator_start=""
guardian_pid=""
watcher_start=""

log() {
  echo "[$(date -Is)] $*"
}

# Linux process identity is /proc/$pid/stat field 22 (starttime). Checking it
# again before signals prevents a recycled PID from receiving STOP or CONT.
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

report_is_valid() {
  local report="$1" step="$2"
  [[ -s "$report" ]] || return 1
  "$PYTHON_BIN" - "$report" "$step" "$ADAPT_EPOCHS" 2>/dev/null 9>&- <<'PY'
import json
import math
import sys

path, expected_step, expected_epochs = sys.argv[1:]
with open(path, "r", encoding="utf-8") as handle:
    report = json.load(handle)
assert int(report["checkpoint_step"]) == int(expected_step)
assert int(report["adapt_epochs"]) == int(expected_epochs)
assert isinstance(report.get("metrics"), dict) and report["metrics"]
metrics = report["metrics"]
for key in (
    "ARC/pass@1",
    "ARC/arc2_holdout30/pass@1",
    "ARC/arc15_hard100/pass@1",
):
    value = metrics[key]
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    assert math.isfinite(value)
all_metrics = metrics["all"]
assert isinstance(all_metrics, dict)
assert math.isfinite(float(all_metrics["accuracy"]))
PY
}

find_trainer_pids() {
  local pid cmdline
  while IFS= read -r pid; do
    pid="${pid//[[:space:]]/}"
    [[ -n "$pid" && -r "$PROC_ROOT/$pid/cmdline" ]] || continue
    cmdline="$(tr '\0' ' ' < "$PROC_ROOT/$pid/cmdline")"
    if [[ "$cmdline" == *"pretrain.py"* && "$cmdline" == *"$RUN_ID"* ]]; then
      echo "$pid"
    fi
  done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
}

gpu_compute_pids() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | tr -d ' ' | sed '/^$/d' || true
}

gpu_utilization() {
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | head -n 1 | tr -d ' '
}

stop_guardian() {
  if [[ -n "$guardian_pid" ]] && kill -0 "$guardian_pid" 2>/dev/null; then
    kill -TERM -- "-$guardian_pid" 2>/dev/null || kill -TERM "$guardian_pid" 2>/dev/null || true
    wait "$guardian_pid" 2>/dev/null || true
  fi
  guardian_pid=""
}

start_guardian() {
  : > "$LEASE_FILE"
  setsid "$GUARDIAN_SCRIPT" \
    "$LEASE_FILE" "$$" "$watcher_start" "$paused_pid" "$paused_start" \
    "$GUARDIAN_TIMEOUT_SECONDS" 5 "${LEASE_FILE}.guardian.log" \
    </dev/null >/dev/null 2>&1 9>&- &
  guardian_pid=$!
}

stop_evaluator() {
  if same_proc "$evaluator_pid" "$evaluator_start"; then
    log "Stopping evaluator PID $evaluator_pid before resuming trainer"
    kill -TERM -- "-$evaluator_pid" 2>/dev/null || kill -TERM "$evaluator_pid" 2>/dev/null || true
    for _ in $(seq 1 50); do
      same_proc "$evaluator_pid" "$evaluator_start" || break
      sleep 0.2 9>&-
    done
    if same_proc "$evaluator_pid" "$evaluator_start"; then
      kill -KILL -- "-$evaluator_pid" 2>/dev/null || kill -KILL "$evaluator_pid" 2>/dev/null || true
    fi
    wait "$evaluator_pid" 2>/dev/null || true
  fi
  evaluator_pid=""
  evaluator_start=""
  rm -f "${LEASE_FILE}.eval" "${LEASE_FILE}.eval.gate"
}

resume_trainer() {
  local state resumed=0
  if [[ -z "$paused_pid" ]]; then
    return 0
  fi
  if ! same_proc "$paused_pid" "$paused_start"; then
    log "Trainer identity no longer matches PID $paused_pid; refusing SIGCONT"
    return 1
  fi

  kill -CONT "$paused_pid" 2>/dev/null || {
    log "Failed to SIGCONT trainer PID $paused_pid"
    return 1
  }
  for _ in $(seq 1 50); do
    state="$(proc_state "$paused_pid")" || true
    if [[ "$state" != T* && "$state" != t* ]]; then
      resumed=1
      break
    fi
    sleep 0.1 9>&-
  done
  if [[ "$resumed" -ne 1 ]]; then
    log "Trainer PID $paused_pid remained stopped after SIGCONT"
    return 1
  fi

  log "Resumed trainer PID $paused_pid"
  rm -f "$LEASE_FILE" "${LEASE_FILE}.eval"
  stop_guardian
  paused_pid=""
  paused_start=""
}

cleanup() {
  local status=$?
  trap - EXIT HUP INT TERM
  set +e
  stop_evaluator
  if ! resume_trainer && [[ "$status" -eq 0 ]]; then
    status=77
  fi
  exit "$status"
}

pause_trainer() {
  local step="$1" state utilization
  local -a trainer_pids=() compute_pids=()
  mapfile -t trainer_pids < <(find_trainer_pids)

  if [[ "${#trainer_pids[@]}" -eq 0 ]]; then
    mapfile -t compute_pids < <(gpu_compute_pids)
    if [[ "${#compute_pids[@]}" -ne 0 ]]; then
      log "Refusing idle-GPU eval: found unrelated GPU PID(s): ${compute_pids[*]}"
      return 1
    fi
    log "No live trainer found; evaluating step $step on the idle GPU"
    return 0
  fi
  if [[ "${#trainer_pids[@]}" -ne 1 ]]; then
    log "Refusing to pause: expected one matching trainer, found ${#trainer_pids[@]}"
    return 1
  fi

  paused_pid="${trainer_pids[0]}"
  paused_start="$(proc_starttime "$paused_pid")" || {
    log "Could not capture trainer identity for PID $paused_pid"
    paused_pid=""
    return 1
  }
  state="$(proc_state "$paused_pid")" || true
  if [[ "$state" == T* || "$state" == t* ]]; then
    log "Trainer PID $paused_pid was already stopped; refusing to adopt it"
    paused_pid=""
    paused_start=""
    return 1
  fi

  start_guardian
  log "Pausing trainer PID $paused_pid for checkpoint step $step"
  if ! kill -STOP "$paused_pid" 2>/dev/null; then
    log "Failed to SIGSTOP trainer PID $paused_pid"
    rm -f "$LEASE_FILE"
    stop_guardian
    paused_pid=""
    paused_start=""
    return 1
  fi

  for _ in $(seq 1 300); do
    if ! same_proc "$paused_pid" "$paused_start"; then
      log "Trainer identity changed while waiting for SIGSTOP"
      rm -f "$LEASE_FILE" "${LEASE_FILE}.eval"
      stop_guardian
      paused_pid=""
      paused_start=""
      return 1
    fi
    state="$(proc_state "$paused_pid")" || true
    utilization="$(gpu_utilization)" || true
    if [[ ( "$state" == T* || "$state" == t* ) && "$utilization" == "0" ]]; then
      return 0
    fi
    sleep 0.1 9>&-
  done

  log "Trainer did not reach State=T with an idle GPU; aborting eval"
  resume_trainer || true
  return 1
}

run_evaluator() {
  local checkpoint="$1" step_dir="$2" batch_size="$3" status eval_identity_tmp gate_file
  eval_identity_tmp="${LEASE_FILE}.eval.tmp.$$"
  gate_file="${LEASE_FILE}.eval.gate"
  rm -f "$gate_file"

  log "Evaluating with adapt_epochs=$ADAPT_EPOCHS batch=$batch_size timeout=${EVAL_TIMEOUT_SECONDS}s"
  set +e
  setsid "$EVALUATOR_LAUNCHER" "$gate_file" "$$" "$watcher_start" "$PROC_ROOT" \
    timeout --signal=TERM --kill-after=30 "$EVAL_TIMEOUT_SECONDS" \
      "$PYTHON_BIN" adapt_and_evaluate_checkpoint.py \
      --checkpoint "$checkpoint" \
      --data-path "$EVAL_DATASET" \
      --output-dir "$EVAL_OUTPUT_DIR" \
      --adapt-epochs "$ADAPT_EPOCHS" \
      "global_batch_size=$batch_size" \
      9>&- > >(tee -a "$step_dir/watcher.log" 9>&-) 2>&1 &
  evaluator_pid=$!
  evaluator_start=""
  for _ in $(seq 1 50); do
    evaluator_start="$(proc_starttime "$evaluator_pid")" || true
    [[ -z "$evaluator_start" ]] || break
    sleep 0.01 9>&-
  done
  if [[ -z "$evaluator_start" ]]; then
    log "Could not capture evaluator identity for PID $evaluator_pid"
    kill -TERM -- "-$evaluator_pid" 2>/dev/null || kill -TERM "$evaluator_pid" 2>/dev/null || true
    wait "$evaluator_pid" 2>/dev/null
    status=77
  else
    if ! printf '%s %s\n' "$evaluator_pid" "$evaluator_start" > "$eval_identity_tmp" \
      || ! mv -f "$eval_identity_tmp" "${LEASE_FILE}.eval"; then
      log "Could not publish evaluator identity lease; keeping launch gate closed"
      status=78
      stop_evaluator
    elif ! : > "$gate_file"; then
      log "Could not release evaluator launch gate"
      status=79
      stop_evaluator
    else
      wait "$evaluator_pid"
      status=$?
    fi
  fi
  evaluator_pid=""
  evaluator_start=""
  rm -f "$eval_identity_tmp" "${LEASE_FILE}.eval" "$gate_file"
  set -e
  return "$status"
}

run_checkpoint_eval() {
  local step="$1"
  local checkpoint="$CHECKPOINT_DIR/step_$step"
  local step_dir="$EVAL_OUTPUT_DIR/step_$step"
  local report="$step_dir/metrics.json"
  local batch_size status

  if report_is_valid "$report" "$step"; then
    log "Skipping step $step; validated report already exists: $report"
    return 0
  fi
  if [[ -e "$report" ]]; then
    log "Existing step $step report is invalid; evaluator will replace it"
  fi

  mkdir -p "$step_dir"
  for batch_size in $EVAL_BATCH_SIZES; do
    if ! pause_trainer "$step"; then
      log "Could not safely acquire GPU for checkpoint step $step"
      return 1
    fi

    status=0
    run_evaluator "$checkpoint" "$step_dir" "$batch_size" || status=$?
    stop_evaluator
    if ! resume_trainer; then
      log "Could not verify trainer resume after checkpoint step $step"
      return 1
    fi

    if [[ "$status" -eq 0 ]] && report_is_valid "$report" "$step"; then
      log "Completed checkpoint evaluation at step $step with batch $batch_size"
      return 0
    fi
    log "Checkpoint evaluation at step $step failed validation with batch $batch_size (status=$status)"
    sleep "$BATCH_RETRY_SECONDS" 9>&-
  done

  log "All eval batch sizes failed for checkpoint step $step; trainer is resumed"
  return 1
}

main() {
  local step report checkpoint attempt
  mkdir -p "$EVAL_OUTPUT_DIR"
  cd "$ROOT_DIR"
  export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONUNBUFFERED=1

  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    log "Another checkpoint-eval watcher owns $LOCK_FILE"
    return 73
  fi
  watcher_start="$(proc_starttime "$$")"
  [[ -n "$watcher_start" ]] || {
    log "Could not capture watcher process identity"
    return 74
  }

  trap cleanup EXIT
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM

  log "Starting DRM checkpoint eval watcher"
  log "run_id=$RUN_ID milestones=[$MILESTONES] batches=[$EVAL_BATCH_SIZES]"

  for step in $MILESTONES; do
    report="$EVAL_OUTPUT_DIR/step_$step/metrics.json"
    checkpoint="$CHECKPOINT_DIR/step_$step"
    if report_is_valid "$report" "$step"; then
      log "Milestone step $step already complete"
      continue
    fi

    while [[ ! -s "$checkpoint" ]]; do
      sleep "$POLL_SECONDS" 9>&-
    done
    log "Detected atomic checkpoint: $checkpoint"

    attempt=1
    while ! run_checkpoint_eval "$step"; do
      if [[ "$attempt" -ge "$FAILURE_RETRY_LIMIT" ]]; then
        log "Deferring step $step after $attempt failed eval round(s); continuing milestone schedule"
        break
      fi
      log "Retrying step $step in ${FAILURE_RETRY_SECONDS}s after failed eval round $attempt"
      sleep "$FAILURE_RETRY_SECONDS" 9>&-
      attempt=$((attempt + 1))
    done
  done

  log "All configured checkpoint milestones have been processed"
}

main "$@"
