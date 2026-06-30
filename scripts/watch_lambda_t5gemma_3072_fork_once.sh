#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
LAMBDA_STATE="${LAMBDA_STATE:-$ROOT_DIR/work/lambda/lambda_t5gemma_last.json}"
REMOTE_RUN_ID="${REMOTE_RUN_ID:-t5gemma2_1b_longmix_3072_bs4ga2_from_chunk12_20260623}"
LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT:-/media/jcole75/8T/arc2026-models/pretrained/$REMOTE_RUN_ID}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
CHUNK_INDEX="${CHUNK_INDEX:-13}"
CHECK_INTERVAL_SECONDS="${CHECK_INTERVAL_SECONDS:-600}"
WAIT_SESSION="${WAIT_SESSION:-t5gemma1b_ctx4096_chunk10_arc2_tttairv}"
EVAL_SESSION="${EVAL_SESSION:-t5gemma1b_ctx3072_chunk13_arc2_tttairv}"

cd "$ROOT_DIR"
mkdir -p "$LOCAL_MODEL_ROOT" "$RUN_BASE" "$ROOT_DIR/work/lambda"

mapfile -t state_lines < <("$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path
state = json.loads(Path("work/lambda/lambda_t5gemma_last.json").read_text())
print(state.get("ssh_user", "ubuntu"))
print(state["ip"])
print(state["ssh_private_key"])
print(state["remote_base"])
PY
)

SSH_USER="${state_lines[0]}"
SSH_IP="${state_lines[1]}"
SSH_KEY="${state_lines[2]}"
REMOTE_BASE="${state_lines[3]}"
CHUNK_NAME="$(printf 'chunk_%04d' "$CHUNK_INDEX")"
REMOTE_MODEL_ROOT="$REMOTE_BASE/models/pretrained/$REMOTE_RUN_ID"
REMOTE_PROGRESS="$REMOTE_BASE/runs/$REMOTE_RUN_ID/state/progress.tsv"

ssh_cmd() {
  ssh -i "$SSH_KEY" \
    -o StrictHostKeyChecking=accept-new \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=6 \
    "$SSH_USER@$SSH_IP" "$@"
}

remote_chunk_ready() {
  ssh_cmd "test -f '$REMOTE_MODEL_ROOT/$CHUNK_NAME/adapter_model.safetensors' || test -f '$REMOTE_MODEL_ROOT/$CHUNK_NAME/adapter_model.bin'"
}

remote_progress_ready() {
  ssh_cmd "awk 'NF && \$1 == $CHUNK_INDEX {found=1} END {exit found ? 0 : 1}' '$REMOTE_PROGRESS' 2>/dev/null"
}

download_chunk() {
  echo "[$(date -Is)] Downloading $CHUNK_NAME from Lambda run $REMOTE_RUN_ID..."
  rsync -az --delete --exclude='checkpoint-*' --info=progress2 \
    -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6" \
    "$SSH_USER@$SSH_IP:$REMOTE_MODEL_ROOT/$CHUNK_NAME" \
    "$LOCAL_MODEL_ROOT/"
}

local_chunk_ready() {
  [[ -f "$LOCAL_MODEL_ROOT/$CHUNK_NAME/adapter_model.safetensors" || -f "$LOCAL_MODEL_ROOT/$CHUNK_NAME/adapter_model.bin" ]]
}

wait_for_local_gpu_slot() {
  if [[ -n "$WAIT_SESSION" && "$WAIT_SESSION" != "none" ]]; then
    while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
      echo "[$(date -Is)] Waiting for local tmux session '$WAIT_SESSION' before 3072 eval..."
      sleep "${WAIT_POLL_SECONDS:-300}"
    done
  fi
}

queue_eval() {
  if tmux has-session -t "$EVAL_SESSION" 2>/dev/null; then
    echo "[$(date -Is)] Eval session $EVAL_SESSION already exists; not queueing duplicate."
    return
  fi
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)_ctx3072"
  echo "[$(date -Is)] Queueing $EVAL_SESSION for $CHUNK_NAME at context 3072."
  tmux new-session -d -s "$EVAL_SESSION" \
    "cd '$ROOT_DIR' && MODEL_ROOT='$LOCAL_MODEL_ROOT' RUN_BASE='$RUN_BASE' LONG_EVAL_MAX_INPUT_LENGTH=3072 LONG_EVAL_BATCH_SIZE=25 LONG_LOSS_EVAL_BATCH_SIZE=2 LONG_EVAL_WANDB_GROUP=t5gemma2-1b-longmix-context-sweeps '$ROOT_DIR/scripts/run_t5gemma2_longmix_chunk_eval_once.sh' '$CHUNK_INDEX' none '$stamp'"
}

while true; do
  if remote_chunk_ready && remote_progress_ready; then
    download_chunk
    if ! local_chunk_ready; then
      echo "[$(date -Is)] ERROR: $CHUNK_NAME did not download cleanly." >&2
      exit 1
    fi
    wait_for_local_gpu_slot
    queue_eval
    echo "[$(date -Is)] 3072 fork watcher complete."
    exit 0
  fi
  echo "[$(date -Is)] Waiting for Lambda $REMOTE_RUN_ID/$CHUNK_NAME..."
  sleep "$CHECK_INTERVAL_SECONDS"
done
