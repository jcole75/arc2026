#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
LAMBDA_STATE="${LAMBDA_STATE:-$ROOT_DIR/work/lambda/lambda_t5gemma_last.json}"
REMOTE_RUN_ID="${REMOTE_RUN_ID:-t5gemma2_1b_longmix_2048_from_3072chunk13_20260624}"
LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/$REMOTE_RUN_ID}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
CHECK_INTERVAL_SECONDS="${CHECK_INTERVAL_SECONDS:-1800}"
MIN_CHUNK_INDEX="${MIN_CHUNK_INDEX:-1}"
MAX_QUEUE_PER_POLL="${MAX_QUEUE_PER_POLL:-4}"
RUN_ONCE="${RUN_ONCE:-false}"
DOWNLOAD_ONLY="${DOWNLOAD_ONLY:-false}"

cd "$ROOT_DIR"
mkdir -p "$LOCAL_MODEL_ROOT" "$RUN_BASE" "$ROOT_DIR/work/lambda"

read_state() {
  "$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path
state = json.loads(Path("work/lambda/lambda_t5gemma_last.json").read_text())
print(state.get("ssh_user", "ubuntu"))
print(state["ip"])
print(state["ssh_private_key"])
print(state["remote_base"])
PY
}

mapfile -t state_lines < <(read_state)
SSH_USER="${state_lines[0]}"
SSH_IP="${state_lines[1]}"
SSH_KEY="${state_lines[2]}"
REMOTE_BASE="${state_lines[3]}"
REMOTE_MODEL_ROOT="$REMOTE_BASE/models/pretrained/$REMOTE_RUN_ID"
REMOTE_PROGRESS="$REMOTE_BASE/runs/$REMOTE_RUN_ID/state/progress.tsv"

ssh_cmd() {
  ssh -i "$SSH_KEY" \
    -o StrictHostKeyChecking=accept-new \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=6 \
    "$SSH_USER@$SSH_IP" "$@"
}

completed_chunks() {
  ssh_cmd "awk 'NF && \$1 ~ /^[0-9]+$/ {print \$1}' '$REMOTE_PROGRESS' 2>/dev/null | sort -n | uniq"
}

chunk_name() {
  printf 'chunk_%04d' "$1"
}

chunk_step() {
  echo $(( "$1" * 12500 ))
}

local_chunk_ready() {
  local chunk="$1"
  local name
  name="$(chunk_name "$chunk")"
  [[ -f "$LOCAL_MODEL_ROOT/$name/adapter_model.safetensors" || -f "$LOCAL_MODEL_ROOT/$name/adapter_model.bin" ]]
}

download_chunk() {
  local chunk="$1"
  local name
  name="$(chunk_name "$chunk")"
  echo "[$(date -Is)] Downloading $name from Lambda..."
  rsync -az --delete --exclude='checkpoint-*' --info=progress2 \
    -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6" \
    "$SSH_USER@$SSH_IP:$REMOTE_MODEL_ROOT/$name" \
    "$LOCAL_MODEL_ROOT/"
}

eval_result_exists() {
  local chunk="$1"
  local step
  step="$(chunk_step "$chunk")"
  local step_padded
  step_padded="$(printf '%07d' "$step")"
  "$PYTHON_BIN" - "$RUN_BASE" "$chunk" "$step_padded" <<'PY'
import json
import sys
from pathlib import Path

run_base = Path(sys.argv[1])
chunk = sys.argv[2]
step_padded = sys.argv[3]
pattern = (
    f"t5gemma2_1b_longmix_chunk{chunk}_arc2_30_tttairv_bs1ga2_*/"
    f"checkpoint_evals/eval_step_{step_padded}/ttt_airv/logs/run_logs/*.json"
)
for path in run_base.glob(pattern):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue
    scoring = data.get("scoring_results") or {}
    if data.get("status") == "completed" and scoring.get("task_results"):
        raise SystemExit(0)
raise SystemExit(1)
PY
}

eval_session_name() {
  echo "t5gemma1b_longmix_chunk${1}_arc2_tttairv"
}

eval_session_exists() {
  tmux has-session -t "$(eval_session_name "$1")" 2>/dev/null
}

latest_eval_session() {
  tmux ls 2>/dev/null \
    | sed -n 's/^\(t5gemma1b_longmix_[^:]*arc2[^:]*\):.*/\1/p' \
    | sort -V \
    | tail -1
}

queue_eval() {
  local chunk="$1"
  local wait_session="$2"
  local session
  local stamp
  session="$(eval_session_name "$chunk")"
  stamp="$(date +%Y%m%d_%H%M%S)"
  echo "[$(date -Is)] Queueing $session wait_session=${wait_session:-none}"
  tmux new-session -d -s "$session" \
    env MODEL_ROOT="$LOCAL_MODEL_ROOT" RUN_BASE="$RUN_BASE" \
      "$ROOT_DIR/scripts/run_t5gemma2_longmix_chunk_eval_once.sh" \
      "$chunk" "${wait_session:-none}" "$stamp"
}

poll_once() {
  local queued=0
  local wait_session
  wait_session="$(latest_eval_session || true)"
  if [[ -z "$wait_session" ]]; then
    wait_session="none"
  fi

  while read -r chunk; do
    [[ -n "$chunk" ]] || continue
    if (( chunk < MIN_CHUNK_INDEX )); then
      continue
    fi
    if eval_result_exists "$chunk"; then
      continue
    fi
    if eval_session_exists "$chunk"; then
      wait_session="$(eval_session_name "$chunk")"
      continue
    fi
    if ! local_chunk_ready "$chunk"; then
      download_chunk "$chunk"
    fi
    if ! local_chunk_ready "$chunk"; then
      echo "[$(date -Is)] WARNING: $chunk did not download cleanly; skipping queue for now" >&2
      continue
    fi
    if [[ "$DOWNLOAD_ONLY" =~ ^(1|true|yes|on)$ ]]; then
      echo "[$(date -Is)] Download-only mode: $chunk is local; not queueing eval."
      continue
    fi
    queue_eval "$chunk" "$wait_session"
    wait_session="$(eval_session_name "$chunk")"
    queued=$(( queued + 1 ))
    if (( queued >= MAX_QUEUE_PER_POLL )); then
      break
    fi
  done < <(completed_chunks)

  echo "[$(date -Is)] Watcher poll complete; queued=$queued"
}

while true; do
  if ! poll_once; then
    echo "[$(date -Is)] Watcher poll failed; will retry" >&2
  fi
  if [[ "$RUN_ONCE" =~ ^(1|true|yes|on)$ ]]; then
    break
  fi
  sleep "$CHECK_INTERVAL_SECONDS"
done
