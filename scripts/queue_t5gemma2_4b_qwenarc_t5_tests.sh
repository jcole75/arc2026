#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"
T5_MODEL_DIR="${T5_MODEL_DIR:-/media/jcole75/8T/arc2026-models/t5gemma2/t5gemma-2-4b-4b-numericchars-dropvision}"

cd "$ROOT_DIR"

wait_for_t5_prepare() {
  while tmux has-session -t t5gemma2_4b_prepare 2>/dev/null; do
    echo "[$(date -Is)] Waiting for t5gemma2_4b_prepare to finish..."
    sleep "$WAIT_POLL_SECONDS"
  done
  if [[ ! -f "$T5_MODEL_DIR/config.json" || ! -f "$T5_MODEL_DIR/model.safetensors.index.json" ]]; then
    echo "ERROR: T5Gemma2 4B numericchars checkpoint is not prepared at $T5_MODEL_DIR" >&2
    exit 1
  fi
}

wait_for_gpu_idle() {
  local idle_count=0
  while true; do
    local compute
    compute="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -z "$compute" ]]; then
      idle_count=$((idle_count + 1))
      if [[ "$idle_count" -ge 2 ]]; then
        echo "[$(date -Is)] GPU compute idle for two polls."
        return 0
      fi
      echo "[$(date -Is)] GPU compute idle; confirming..."
    else
      idle_count=0
      echo "[$(date -Is)] Waiting for GPU idle; active PIDs: $compute"
    fi
    sleep "$WAIT_POLL_SECONDS"
  done
}

echo "[$(date -Is)] Queueing T5Gemma2 4B numericchars and QwenARC-T5 tests."
wait_for_t5_prepare
wait_for_gpu_idle

echo "[$(date -Is)] Starting T5Gemma2 4B numericchars hard-3 run."
BASE_MODEL="$T5_MODEL_DIR" bash "$ROOT_DIR/scripts/run_t5gemma2_4b_numericchars_pretrain1k_ttt_airv.sh"

wait_for_gpu_idle

echo "[$(date -Is)] Starting QwenARC-T5 upper-half hard-3 packaged eval."
bash "$ROOT_DIR/scripts/run_qwenarc_t5_upperhalf_hard3_eval.sh"

echo "[$(date -Is)] Test queue complete."
