#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
WAIT_SESSION="${WAIT_SESSION:-codet5_ttt_airv_zeroshot_20260608_184820}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"
STAMP="${NVARC_DBLOCK_LOCAL_STAMP:-$(date +%Y%m%d_%H%M%S)}"

cd "$ROOT_DIR"

echo "[$(date -Is)] Queue NVARC block-local hard100 after CodeT5"
echo "wait_session=${WAIT_SESSION:-<none>}"
echo "stamp=$STAMP"

if [[ -n "$WAIT_SESSION" ]]; then
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    echo "[$(date -Is)] Waiting for tmux session '$WAIT_SESSION' to finish..."
    sleep "$WAIT_POLL_SECONDS"
  done
  echo "[$(date -Is)] Wait session finished or not present: $WAIT_SESSION"
fi

exec env NVARC_DBLOCK_LOCAL_STAMP="$STAMP" \
  "$ROOT_DIR/scripts/run_nvarc_qwen2b_diffusionblocks_blocklocal_full100.sh"
