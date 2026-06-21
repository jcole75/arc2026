#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
PYTHON_BIN="${PYTHON_BIN:-/media/jcole75/Acer/arc2026-envs/qwen35-fast/bin/python}"
WAIT_SESSION="${WAIT_SESSION:-t5gemma9b2b_hard10_queue}"
RUN_BASE="${RUN_BASE:-/media/jcole75/8T/arc2026-runs}"
QUEUE_ROOT="${QUEUE_ROOT:-$RUN_BASE/qwen35_4b_arc2_holdout30_after_current_20260619_queue}"
QUEUE_LOG="$QUEUE_ROOT/queue.log"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"

SOURCE_MODEL="${QWEN35_4B_SOURCE_MODEL:-/media/jcole75/Acer/arc2026-models/qwen/qwen3.5-4b}"
NUMERIC_MODEL="${QWEN35_4B_NUMERICCHARS_MODEL_PATH:-/media/jcole75/8T/arc2026-models/qwen/qwen3.5-4b-numericchars-textonly}"

cd "$ROOT_DIR"
mkdir -p "$QUEUE_ROOT" "$(dirname "$NUMERIC_MODEL")"
exec > >(tee -a "$QUEUE_LOG") 2>&1

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "ERROR: missing required file: $path" >&2
    exit 1
  fi
}

wait_for_session() {
  local session="$1"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[$(date -Is)] Waiting for tmux session '$session' to finish..."
    while tmux has-session -t "$session" 2>/dev/null; do
      sleep "$WAIT_POLL_SECONDS"
    done
  fi
  echo "[$(date -Is)] Session '$session' is not active."
}

wait_for_gpu_idle() {
  local idle_count=0
  while true; do
    local compute_pids
    compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -z "$compute_pids" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "[$(date -Is)] GPU compute idle for two polls."
        return 0
      fi
      echo "[$(date -Is)] GPU compute idle; confirming..."
    else
      idle_count=0
      echo "[$(date -Is)] Waiting for GPU idle; active PIDs: $compute_pids"
    fi
    sleep "$WAIT_POLL_SECONDS"
  done
}

export_numeric_model_if_needed() {
  if [[ -f "$NUMERIC_MODEL/model.safetensors.index.json" && -f "$NUMERIC_MODEL/config.json" && -f "$NUMERIC_MODEL/tokenizer.json" ]]; then
    echo "[$(date -Is)] Reusing existing numericchars model: $NUMERIC_MODEL"
    return 0
  fi

  require_file "$SOURCE_MODEL/config.json"
  require_file "$SOURCE_MODEL/model.safetensors.index.json"
  echo "[$(date -Is)] Exporting Qwen3.5 4B text-only numericchars model."
  echo "source=$SOURCE_MODEL"
  echo "output=$NUMERIC_MODEL"
  "$PYTHON_BIN" scripts/export_numericchars_causal_lm.py \
    --source "$SOURCE_MODEL" \
    --output "$NUMERIC_MODEL" \
    --model-max-length 2048 \
    --max-generation-length 1024 \
    --max-shard-size-gb 5.0
}

run_qwen35_arc2() {
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local run_name="qwen35_4b_numericchars_pretrain2k_arc2_holdout30_ttt256_airv50_${stamp}"
  local run_root="$RUN_BASE/$run_name"

  echo
  echo "======================================================================"
  echo "[$(date -Is)] Starting Qwen3.5 4B ARC2 holdout30 matched run"
  echo "run_name=$run_name"
  echo "numeric_model=$NUMERIC_MODEL"
  echo "settings: pretrain_examples=2000 pretrain_steps=500 effective_batch=4 ttt=256 airv=50 input=2048 target/gen=1024 train_bs=2 ga=2 eval_bs=16"
  echo "======================================================================"

  export PYTHONUNBUFFERED=1
  export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
  export ARC_SKIP_GIT_CHANGES_ARCHIVE="${ARC_SKIP_GIT_CHANGES_ARCHIVE:-1}"
  export QWEN35_4B_NUMERICCHARS_MODEL_PATH="$NUMERIC_MODEL"
  export RUN_NAME="$run_name"
  export RUN_ROOT="$run_root"
  export WANDB_NAME="$run_name"
  export WANDB_RUN_NAME="$run_name"
  export WANDB_PROJECT="${WANDB_PROJECT:-arc2026-qwen35-4b}"
  export WANDB_MODE="${WANDB_MODE:-online}"

  exec "$ROOT_DIR/scripts/run_qwen35_4b_numericchars_pretrain2k_arc2_holdout30_ttt_airv.sh"
}

echo "======================================================================"
echo "[$(date -Is)] Qwen3.5 4B ARC2 holdout30 queue"
echo "wait_session=$WAIT_SESSION"
echo "queue_log=$QUEUE_LOG"
echo "source_model=$SOURCE_MODEL"
echo "numeric_model=$NUMERIC_MODEL"
echo "======================================================================"

require_file "$ROOT_DIR/scripts/run_qwen35_4b_numericchars_pretrain2k_arc2_holdout30_ttt_airv.sh"
wait_for_session "$WAIT_SESSION"
wait_for_gpu_idle
export_numeric_model_if_needed
wait_for_gpu_idle
run_qwen35_arc2
