#!/usr/bin/env bash
set -euo pipefail

# Durable, completion-gated handoff from the protected width-1280 hard10
# evaluation to the ClockFiLM-memory GH200 speed screen.
#
# This script is intentionally separate from run_clockfilm_memory_screen_gh200.sh:
# the latter never waits and remains the final authority on whether takeover is
# safe.  This queue only waits for the named, ownership-checked hard10 session,
# validates its final TTT/AIRV artifacts, and then invokes that strict preflight.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-${DRM_PYTHON:-$REMOTE_BASE/venv/bin/python}}"
TAKEOVER_SCRIPT="$ROOT_DIR/scripts/run_clockfilm_memory_screen_gh200.sh"

PROTECTED_SESSION="${DRM_MEMORY_PREDECESSOR_SESSION:-w1280_step50k_hard10_20260728}"
EXPECTED_START_FRAGMENT="${DRM_MEMORY_PREDECESSOR_COMMAND:-run_w1280_step50k_arc15_hard10_gh200.sh}"
HARD10_RUN_ROOT="${DRM_MEMORY_PREDECESSOR_RUN_ROOT:-$REMOTE_BASE/runs/w1280_step50k_arc15_hard10_20260728}"
HARD10_ADAPT_ROOT="$HARD10_RUN_ROOT/adapted_ttt4994_b88_muon2e3"
HARD10_FINAL_METRICS="$HARD10_RUN_ROOT/adapted_airv300_b256/step_4994/metrics.json"
WIDTH1280_GATE="${DRM_WIDTH1280_500K_CHECKPOINT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints/step_500000}"

POLL_SECONDS="${DRM_MEMORY_QUEUE_POLL_SECONDS:-30}"
QUEUE_ACK_VALUE="I_CONFIRM_QUEUE_AFTER_VERIFIED_W1280_HARD10"
ACTION=""

usage() {
  cat <<EOF
Usage:
  queue_clockfilm_memory_speed_after_hard10_gh200.sh --dry-run
  DRM_GH200_QUEUE_ACK=$QUEUE_ACK_VALUE \\
    queue_clockfilm_memory_speed_after_hard10_gh200.sh --queue

The --queue form must run inside a durable tmux session. It:
  1. verifies ownership of $PROTECTED_SESSION;
  2. waits only for that session to exit;
  3. requires the exact 4,994-step TTT report/checkpoint and final AIRV metrics;
  4. delegates to the strict GH200 takeover preflight; and
  5. launches only the speed phase.

It never kills, interrupts, or replaces another process. If the predecessor
fails or an unexpected job appears, takeover is refused.
EOF
}

if (( $# != 1 )); then
  usage >&2
  exit 2
fi
case "$1" in
  --dry-run)
    ACTION="dry-run"
    ;;
  --queue)
    ACTION="queue"
    ;;
  --help|-h)
    usage
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ ! "$POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "DRM_MEMORY_QUEUE_POLL_SECONDS must be a positive integer" >&2
  exit 2
fi

if [[ "$ACTION" == "dry-run" ]]; then
  echo "[memory-queue] predecessor_session=$PROTECTED_SESSION"
  echo "[memory-queue] predecessor_run_root=$HARD10_RUN_ROOT"
  echo "[memory-queue] required_final_metrics=$HARD10_FINAL_METRICS"
  echo "[memory-queue] width1280_gate=$WIDTH1280_GATE"
  echo "[memory-queue] next_phase=speed"
  exec bash "$TAKEOVER_SCRIPT" --dry-run speed
fi

if [[ "${DRM_GH200_QUEUE_ACK:-}" != "$QUEUE_ACK_VALUE" ]]; then
  echo "refusing queue without exact acknowledgement:" >&2
  echo "  DRM_GH200_QUEUE_ACK=$QUEUE_ACK_VALUE" >&2
  exit 3
fi
if [[ -z "${TMUX:-}" ]]; then
  echo "refusing non-durable queue: launch this script inside tmux" >&2
  exit 3
fi
for command_name in tmux nvidia-smi sha256sum; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "required queue command is unavailable: $command_name" >&2
    exit 1
  fi
done
for required_path in "$PYTHON_BIN" "$TAKEOVER_SCRIPT" "$WIDTH1280_GATE"; do
  if [[ ! -s "$required_path" ]]; then
    echo "required queue input/readiness gate is missing: $required_path" >&2
    exit 1
  fi
done

current_session="$(tmux display-message -p '#S')"
if [[ "$current_session" == "$PROTECTED_SESSION" ]]; then
  echo "queue must not run inside the protected predecessor session" >&2
  exit 3
fi
if ! tmux has-session -t "$PROTECTED_SESSION" 2>/dev/null; then
  echo "refusing unattended queue: predecessor session is not active" >&2
  exit 4
fi
predecessor_start="$(
  tmux list-panes -t "$PROTECTED_SESSION" -F '#{pane_start_command}'
)"
if [[ "$predecessor_start" != *"$EXPECTED_START_FRAGMENT"* ]]; then
  echo "refusing queue: predecessor session ownership is unexpected" >&2
  echo "expected command fragment: $EXPECTED_START_FRAGMENT" >&2
  echo "observed start command: $predecessor_start" >&2
  exit 4
fi

echo "[memory-queue] $(date -Is) verified predecessor=$PROTECTED_SESSION"
echo "[memory-queue] waiting without interrupting it; poll_seconds=$POLL_SECONDS"
while tmux has-session -t "$PROTECTED_SESSION" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done
echo "[memory-queue] $(date -Is) predecessor session exited"

"$PYTHON_BIN" - \
  "$HARD10_ADAPT_ROOT/finetune_report.json" \
  "$HARD10_ADAPT_ROOT/latest_checkpoint.json" \
  "$HARD10_ADAPT_ROOT" \
  "$HARD10_FINAL_METRICS" <<'PY'
import json
from pathlib import Path
import sys

report_path, latest_path, adapt_root, metrics_path = map(Path, sys.argv[1:])
for path in (report_path, latest_path, metrics_path):
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"predecessor completion artifact is missing: {path}")

report = json.loads(report_path.read_text(encoding="utf-8"))
steps = int(report["adaptation"]["optimizer_steps"])
if steps != 4_994:
    raise SystemExit(f"predecessor expected 4,994 updates, found {steps}")

latest = json.loads(latest_path.read_text(encoding="utf-8"))
checkpoint = Path(adapt_root) / latest["checkpoint"]
if checkpoint.name != "step_4994" or not checkpoint.is_file():
    raise SystemExit(f"predecessor final checkpoint is invalid: {checkpoint}")

metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
aggregate = metrics.get("metrics", {}).get("all")
if not isinstance(aggregate, dict):
    raise SystemExit(f"predecessor final metrics are malformed: {metrics_path}")
for key in ("accuracy", "lm_loss"):
    value = float(aggregate[key])
    if not (value == value and abs(value) != float("inf")):
        raise SystemExit(f"predecessor metric {key} is not finite: {value}")

print(
    "[memory-queue] verified predecessor completion: "
    f"steps={steps} checkpoint={checkpoint} metrics={metrics_path}"
)
PY

# Give the predecessor's CUDA context a short grace period to disappear.  The
# delegated takeover script still performs the authoritative GPU/process/tmux
# checks and refuses rather than retrying if anything remains or appears.
sleep "$POLL_SECONDS"

echo "[memory-queue] $(date -Is) delegating to strict GH200 preflight"
export DRM_GH200_TAKEOVER=I_CONFIRM_W1280_500K_AND_STEP50K_EVAL_ARE_COMPLETE
exec bash "$TAKEOVER_SCRIPT" --takeover speed
