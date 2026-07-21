#!/usr/bin/env bash
set -uo pipefail

REMOTE_BASE="${REMOTE_BASE:-/lambda/nfs/east-3/arc2026-t5gemma9b2b-ul2}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo}"
RUN_ID="${RUN_ID:-t5gemma2_1b_longmix_r64_continue_20260714}"
RUN_ROOT="$REMOTE_BASE/runs/$RUN_ID"
STATE_DIR="$RUN_ROOT/state"
STATUS_FILE="$STATE_DIR/supervisor_status.json"
LOG_FILE="$RUN_ROOT/supervisor.log"
LOCK_FILE="$STATE_DIR/supervisor.lock"
RETRY_SECONDS="${RETRY_SECONDS:-300}"
TOTAL_CHUNKS="${TOTAL_CHUNKS:-1000}"
HF_PROBE_URL="${HF_PROBE_URL:-https://huggingface.co/datasets/mindware/arc-agi-mega/resolve/d5c0d62456f7101b32446743c1c502de51b5f3ba/data/train/arc_json/train-000055.jsonl.gz}"

mkdir -p "$STATE_DIR"
exec >>"$LOG_FILE" 2>&1
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date -Is)] Another T5Gemma supervisor holds $LOCK_FILE; exiting."
  exit 0
fi

write_status() {
  local state="$1" message="$2" completed="${3:-0}" attempt="${4:-0}"
  local tmp="$STATUS_FILE.tmp"
  printf '{\n  "updated_at": "%s",\n  "state": "%s",\n  "message": "%s",\n  "completed_chunk": %s,\n  "attempt": %s,\n  "pid": %s\n}\n' \
    "$(date -Is)" "$state" "$message" "$completed" "$attempt" "$$" >"$tmp"
  mv "$tmp" "$STATUS_FILE"
}

completed_chunk() {
  awk 'NF && $1 ~ /^[0-9]+$/ {chunk=$1} END {print chunk+0}' "$STATE_DIR/progress.tsv" 2>/dev/null || printf '0\n'
}

trap 'rc=$?; write_status stopped "supervisor exited with code $rc" "$(completed_chunk)" 0; exit "$rc"' INT TERM HUP

if [[ -f "$REMOTE_BASE/secrets.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$REMOTE_BASE/secrets.env"
  set +a
fi

export ROOT_DIR
export PYTHON_BIN="$REMOTE_BASE/venv/bin/python"
export RUN_BASE="$REMOTE_BASE/runs"
export MODEL_BASE="$REMOTE_BASE/models/pretrained"
export HF_HOME="$REMOTE_BASE/hf_cache"
export HF_HUB_CACHE="$REMOTE_BASE/hf_cache/hub"
export HF_DATASETS_CACHE="$REMOTE_BASE/hf_datasets_cache"
export TRANSFORMERS_CACHE="$REMOTE_BASE/hf_cache"
export HF_XET_CACHE="$REMOTE_BASE/hf_cache/xet"
export STAMP=20260714_181016
export RUN_ID
export TOTAL_EXAMPLES=100000000
export CHUNK_EXAMPLES=100000
export BASE_MODEL_INITIAL=/lambda/nfs/east-3/arc2026-t5gemma-longmix/models/pretrained/t5gemma2_1b_longmix_r64_from_chunk129_20260714
export INITIAL_COMPLETED_EXAMPLES=12900000
export INITIAL_COMPLETED_STEPS=1612500
export CHUNK_INDEX_OFFSET=129
export TRAIN_BATCH_SIZE=8
export GRAD_ACC=1
export NUM_PROCESSES=1
export MAX_INPUT_LENGTH=2048
export SAVE_STEPS=12500
export SAVE_TOTAL_LIMIT=2
export RUN_CHUNK_EVALS=false
export LONG_PRETRAIN_LR=8e-6
export LONG_PRETRAIN_WEIGHT_DECAY=0.01
export LONG_PRETRAIN_WARMUP_RATIO=0.03
export LONG_PRETRAIN_LR_SCHEDULER_TYPE=linear
export LONG_PRETRAIN_SNAKE_FRACTION=0.10
export LONG_PRETRAIN_USE_SWP=false
export ARC_ENABLE_WANDB=true
export ARC_WANDB_USE_GLOBAL_STEP=true
export WANDB_MODE=online
export WANDB_PROJECT=arc2026-t5gemma
export WANDB_RESUME=must
export LONG_PRETRAIN_WANDB_RUN_ID=t5gemma2_1b_longmix_2048_from_3072chunk13_20260624_pretrain
export LONG_PRETRAIN_WANDB_NAME=t5gemma2_1b_longmix_2048_from_3072chunk13_20260624_pretrain
export LONG_PRETRAIN_WANDB_GROUP=t5gemma2_1b_longmix_2048_from_3072chunk13_20260624

attempt=0
while true; do
  done_chunk="$(completed_chunk)"
  if (( done_chunk >= TOTAL_CHUNKS )); then
    write_status complete "all chunks completed" "$done_chunk" "$attempt"
    echo "[$(date -Is)] Training complete through chunk $done_chunk."
    exit 0
  fi

  while ! curl -fsSL --connect-timeout 15 --max-time 60 -r 0-1023 -o /dev/null "$HF_PROBE_URL"; do
    write_status waiting_for_huggingface "dataset probe failed" "$done_chunk" "$attempt"
    echo "[$(date -Is)] Hugging Face dataset probe failed; retrying in $RETRY_SECONDS seconds."
    sleep "$RETRY_SECONDS"
  done

  attempt=$((attempt + 1))
  write_status running "launching from latest completed chunk" "$done_chunk" "$attempt"
  echo "[$(date -Is)] Supervisor attempt $attempt; resuming after chunk $done_chunk."
  cd "$ROOT_DIR" || exit 1
  bash scripts/run_t5gemma2_1b_longmix_chunked_pretrain.sh
  rc=$?
  done_chunk="$(completed_chunk)"
  if (( rc == 0 && done_chunk >= TOTAL_CHUNKS )); then
    write_status complete "all chunks completed" "$done_chunk" "$attempt"
    exit 0
  fi
  write_status retry_wait "trainer exited with code $rc" "$done_chunk" "$attempt"
  echo "[$(date -Is)] Trainer exited rc=$rc after chunk $done_chunk; retrying in $RETRY_SECONDS seconds."
  sleep "$RETRY_SECONDS"
done
