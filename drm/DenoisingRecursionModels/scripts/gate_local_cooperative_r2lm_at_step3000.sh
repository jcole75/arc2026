#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_capacity_tournament_only6k_20260721}"
EMA_CHECKPOINT="$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_3000"
RESULT_ROOT="$ROOT_DIR/results/$GROUP_ID"
TRAIN_PATTERN="finetune_checkpoint.py.*checkpoints/$GROUP_ID/adapted/cooperative"
mkdir -p "$RESULT_ROOT/.locks"
exec 9>"$RESULT_ROOT/.locks/step3000_gate.lock"
if ! flock -n 9; then
  echo "[step3000-gate] another watcher owns the gate" >&2
  exit 1
fi
exec > >(tee -a "$RESULT_ROOT/step3000_gate.log") 2>&1

echo "[step3000-gate] $(date -Is) waiting for $EMA_CHECKPOINT"
while [[ ! -s "$EMA_CHECKPOINT" ]]; do
  pgrep -f "$TRAIN_PATTERN" >/dev/null || {
    echo "[step3000-gate] training exited before the EMA checkpoint" >&2
    exit 2
  }
  sleep 5
done

pid="$(pgrep -f "$TRAIN_PATTERN" | head -n 1)"
echo "[step3000-gate] $(date -Is) checkpoint durable; interrupting pid=$pid"
kill -INT "$pid"
for _ in $(seq 1 60); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
if kill -0 "$pid" 2>/dev/null; then
  echo "[step3000-gate] training did not stop after SIGINT" >&2
  exit 3
fi

echo "[step3000-gate] $(date -Is) starting matched diagnostics"
exec "$ROOT_DIR/scripts/run_local_cooperative_r2lm_capacity_step3000_diagnostics.sh"
