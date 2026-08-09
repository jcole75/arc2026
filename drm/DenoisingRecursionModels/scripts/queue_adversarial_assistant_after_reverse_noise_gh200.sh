#!/usr/bin/env bash
set -euo pipefail

# GPU-idle, fail-closed handoff. The scheduling predecessor can be a later
# authorized experiment, while PREDECESSOR_ROOT remains the completed
# reverse/noise scientific prerequisite validated below.
# A valid negative AAR gate still writes COMPLETE and releases the waiter.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_adversarial_assistant_recurrence_20260730}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PREDECESSOR_ROOT="${DRM_AAR_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/reverse_noise_w1024_arc1_20260730}"
PREDECESSOR_SESSION="${DRM_AAR_PREDECESSOR_SESSION:-reverse_noise_program}"
SCHEDULING_PREDECESSOR_ROOT="${DRM_AAR_SCHEDULING_PREDECESSOR_ROOT:-}"
OUTPUT_ROOT="${DRM_AAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730}"
RUNNER="$ROOT_DIR/scripts/run_adversarial_assistant_recurrence_gh200.sh"

[[ "${DRM_AAR_AUTHORIZED:-0}" == 1 ]] || {
  echo "AAR queue requires DRM_AAR_AUTHORIZED=1" >&2
  exit 1
}

mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/.queue.lock"
while ! flock -n 8; do
  echo "[$(date -Is)] waiting for existing AAR queue lock"
  sleep 300
done
exec > >(tee -a "$OUTPUT_ROOT/queue.log") 2>&1

block_forever() {
  local marker="$1"
  shift
  touch "$OUTPUT_ROOT/BLOCKED" "$OUTPUT_ROOT/$marker"
  while true; do
    echo "[$(date -Is)] blocked: $*"
    sleep 300
  done
}

[[ -s "$RUNNER" ]] || {
  block_forever BLOCKED_MISSING_RUNNER "missing AAR runner: $RUNNER"
}
echo "[$(date -Is)] queued AAR behind session=$PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] waiting for scheduling predecessor=$PREDECESSOR_SESSION"
  sleep 60
done
if [[ -n "$SCHEDULING_PREDECESSOR_ROOT" ]]; then
  if find "$SCHEDULING_PREDECESSOR_ROOT" -maxdepth 1 -type f \
    -name 'BLOCKED*' -print -quit 2>/dev/null | grep -q .; then
    block_forever BLOCKED_SCHEDULING_PREDECESSOR \
      "scheduling predecessor is blocked: $SCHEDULING_PREDECESSOR_ROOT"
  fi
  [[ -e "$SCHEDULING_PREDECESSOR_ROOT/COMPLETE" ]] || {
    block_forever BLOCKED_MISSING_SCHEDULING_PREDECESSOR_COMPLETE \
      "scheduling predecessor exited without COMPLETE: $SCHEDULING_PREDECESSOR_ROOT"
  }
fi
if [[ ! -e "$PREDECESSOR_ROOT/COMPLETE" ]] && find "$PREDECESSOR_ROOT" \
  -maxdepth 1 -type f -name 'BLOCKED*' -print -quit 2>/dev/null |
  grep -q .; then
  block_forever BLOCKED_PREDECESSOR \
    "reverse/noise is blocked without a valid COMPLETE"
fi
[[ -e "$PREDECESSOR_ROOT/COMPLETE" ]] || {
  block_forever BLOCKED_MISSING_PREDECESSOR_COMPLETE \
    "reverse/noise exited without COMPLETE"
}
for required in "$PREDECESSOR_ROOT/program_manifest.json" "$PREDECESSOR_ROOT/r1_promotion.json"; do
  [[ -s "$required" ]] || {
    block_forever BLOCKED_INVALID_PREDECESSOR_COMPLETE \
      "reverse/noise COMPLETE is invalid: missing $required"
  }
done
if ! "$PYTHON_BIN" - "$PREDECESSOR_ROOT/program_manifest.json" \
  "$PREDECESSOR_ROOT/r1_promotion.json" <<'PY'
import json
from pathlib import Path
import sys
manifest, promotion = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
if manifest.get("schema_version") != 1 or not manifest.get("source"):
    raise SystemExit("reverse/noise COMPLETE is invalid: bad program manifest")
if not isinstance(promotion.get("promoted"), bool):
    raise SystemExit("reverse/noise COMPLETE is invalid: missing R1 gate result")
PY
then
  block_forever BLOCKED_INVALID_PREDECESSOR_COMPLETE \
    "reverse/noise COMPLETE contract validation failed"
fi
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
  grep -q '[0-9]'; do
  echo "[$(date -Is)] waiting for exclusive GPU ownership"
  sleep 30
done
[[ ! -e "$OUTPUT_ROOT/COMPLETE" ]] || { echo "AAR already complete"; exit 0; }
if ROOT_DIR="$ROOT_DIR" DRM_REMOTE_BASE="$REMOTE_BASE" \
  PYTHON_BIN="$PYTHON_BIN" DRM_AAR_OUTPUT_ROOT="$OUTPUT_ROOT" \
  DRM_AAR_AUTHORIZED=1 bash "$RUNNER" \
  && [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "[$(date -Is)] AAR completion contract satisfied"
  exit 0
fi
block_forever BLOCKED_EXPERIMENT_FAILURE \
  "AAR runner exited without a valid COMPLETE"
