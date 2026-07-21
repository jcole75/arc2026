#!/usr/bin/env bash
set -euo pipefail

# Lightweight wait wrapper used to hand a GH200 to the shared factorial worker.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
WAIT_TMUX_SESSION="${DRM_WAIT_TMUX_SESSION:-}"
WAIT_FILE="${DRM_WAIT_FILE:-}"
WAIT_SYSTEMD_UNIT="${DRM_WAIT_SYSTEMD_UNIT:-}"
WAIT_GPU_USED_MIB="${DRM_WAIT_GPU_USED_MIB:-2048}"
POLL_SECONDS="${DRM_WAIT_POLL_SECONDS:-30}"

if [[ -n "$WAIT_TMUX_SESSION" ]]; then
  echo "[scaling-wait] waiting for tmux session=$WAIT_TMUX_SESSION"
  while tmux has-session -t "$WAIT_TMUX_SESSION" 2>/dev/null; do
    sleep "$POLL_SECONDS"
  done
fi

if [[ -n "$WAIT_FILE" ]]; then
  echo "[scaling-wait] waiting for required file=$WAIT_FILE"
  while [[ ! -s "$WAIT_FILE" ]]; do
    sleep "$POLL_SECONDS"
  done
fi

if [[ -n "$WAIT_SYSTEMD_UNIT" ]]; then
  echo "[scaling-wait] waiting for systemd unit=$WAIT_SYSTEMD_UNIT"
  while systemctl --user is-active --quiet "$WAIT_SYSTEMD_UNIT"; do
    sleep "$POLL_SECONDS"
  done
fi

echo "[scaling-wait] waiting for GPU memory <= ${WAIT_GPU_USED_MIB} MiB"
while true; do
  used="$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk '{sum += $1} END {print sum+0}')"
  if (( used <= WAIT_GPU_USED_MIB )); then
    break
  fi
  sleep "$POLL_SECONDS"
done

cd "$ROOT_DIR"
if [[ -f "$REMOTE_BASE/secrets.env" ]]; then
  set -a
  # shellcheck disable=SC1090,SC1091
  source "$REMOTE_BASE/secrets.env"
  set +a
fi

echo "[scaling-wait] handoff complete; launching factorial worker"
exec bash "$ROOT_DIR/scripts/queue_support_scaling_factorial.sh"
