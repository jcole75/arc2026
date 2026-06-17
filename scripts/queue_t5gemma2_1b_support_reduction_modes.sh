#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
WAIT_SESSION="${WAIT_SESSION:-t5gemma_support_real1_colorrow}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-120}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-60}"
STAMP="${T5GEMMA2_1B_SUPPORT_QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_BASE="${RUN_BASE:-/media/jcole75/Acer/arc2026-runs}"
MODES_CSV="${T5GEMMA2_1B_SUPPORT_MODES:-original,color_row,half_both}"

cd "$ROOT_DIR"
mkdir -p logs "$RUN_BASE"

wait_for_session() {
  local session="$1"
  if [[ -z "$session" ]]; then
    return 0
  fi
  while tmux has-session -t "$session" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session '$session' to finish..."
    sleep "$WAIT_POLL_SECONDS"
  done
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
      echo "[$(date -Is)] GPU compute idle; waiting one more poll."
    else
      idle_count=0
      echo "[$(date -Is)] Waiting for GPU compute to go idle; active PIDs: $compute"
    fi
    sleep "$GPU_POLL_SECONDS"
  done
}

echo "[$(date -Is)] T5Gemma support-reduction mode queue"
echo "wait_session=${WAIT_SESSION:-<none>}"
echo "modes=$MODES_CSV"
echo "stamp=$STAMP"

wait_for_session "$WAIT_SESSION"
wait_for_gpu_idle

IFS=',' read -r -a MODES <<< "$MODES_CSV"
for raw_mode in "${MODES[@]}"; do
  mode="$(echo "$raw_mode" | xargs)"
  if [[ -z "$mode" ]]; then
    continue
  fi
  safe_mode="${mode//[^A-Za-z0-9_]/_}"
  export T5GEMMA2_1B_TTT_SUPPORT_PAIR_MODE="$mode"
  export T5GEMMA2_1B_INFERENCE_SUPPORT_PAIR_MODE="$mode"
  export T5GEMMA2_1B_SUPPORT_STAMP="${STAMP}_${safe_mode}"
  export RUN_ROOT="$RUN_BASE/${STAMP}_t5gemma_support_${safe_mode}_10task"
  echo "[$(date -Is)] Starting mode=$mode run_root=$RUN_ROOT"
  scripts/run_t5gemma2_1b_support_reduction_real1color.sh
  echo "[$(date -Is)] Finished mode=$mode"
  wait_for_gpu_idle
done

echo "[$(date -Is)] T5Gemma support-reduction mode queue complete"
