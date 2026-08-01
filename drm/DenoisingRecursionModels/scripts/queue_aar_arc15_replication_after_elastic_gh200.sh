#!/usr/bin/env bash
set -euo pipefail

# Fail-closed, GPU-idle insertion:
# elastic_dense_anytime_after_itemwise -> ARC1.5 attack replication -> width.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_aar_arc15_replication_20260731}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PREDECESSOR_SESSION="${DRM_ARC15_ATTACK_PREDECESSOR_SESSION:-elastic_dense_anytime_after_itemwise}"
PREDECESSOR_ROOT="${DRM_ARC15_ATTACK_PREDECESSOR_ROOT:-$REMOTE_BASE/runs/elastic_dense_anytime_w1024_arc1_20260731}"
OUTPUT_ROOT="${DRM_ARC15_ATTACK_OUTPUT_ROOT:-$REMOTE_BASE/runs/aar_attack_arc15_hard10_replication_w1024_20260731}"
RUNNER="$ROOT_DIR/scripts/run_aar_arc15_hard10_replication_gh200.sh"

[[ "${DRM_ARC15_ATTACK_AUTHORIZED:-0}" == 1 ]] || {
  echo "ARC1.5 attack-replication queue requires DRM_ARC15_ATTACK_AUTHORIZED=1" >&2
  exit 1
}
[[ -s "$RUNNER" ]] || {
  echo "missing ARC1.5 attack-replication runner: $RUNNER" >&2
  exit 1
}
mkdir -p "$OUTPUT_ROOT"
exec 8>"$OUTPUT_ROOT/.queue.lock"
flock -n 8 || {
  echo "another ARC1.5 attack-replication queue owns $OUTPUT_ROOT" >&2
  exit 1
}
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

echo "[$(date -Is)] queued ARC1.5 attack replication after $PREDECESSOR_SESSION"
while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] waiting for predecessor=$PREDECESSOR_SESSION"
  sleep 60
done
if find "$PREDECESSOR_ROOT" -maxdepth 1 -type f -name 'BLOCKED*' \
  -print -quit 2>/dev/null | grep -q .; then
  block_forever BLOCKED_PREDECESSOR \
    "elastic predecessor is blocked: $PREDECESSOR_ROOT"
fi
for required in "$PREDECESSOR_ROOT/COMPLETE" "$PREDECESSOR_ROOT/COMPLETE.json"; do
  [[ -s "$required" || -e "$required" ]] || {
    block_forever BLOCKED_MISSING_PREDECESSOR_COMPLETE \
      "elastic predecessor lacks completion artifact: $required"
  }
done
if ! "$PYTHON_BIN" - "$PREDECESSOR_ROOT/COMPLETE.json" <<'PY'
import json
from pathlib import Path
import sys
payload = json.loads(Path(sys.argv[1]).read_text())
if payload.get("schema_version") != 1 or payload.get("status") != "complete":
    raise SystemExit("invalid elastic completion contract")
PY
then
  block_forever BLOCKED_INVALID_PREDECESSOR_COMPLETE \
    "elastic predecessor completion JSON is invalid"
fi

while true; do
  set +e
  compute_owners="$(
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
      2>>"$OUTPUT_ROOT/queue.log"
  )"
  status=$?
  set -e
  (( status == 0 )) || {
    block_forever BLOCKED_GPU_OWNER_QUERY "nvidia-smi GPU-owner query failed"
  }
  [[ -z "${compute_owners//[[:space:]]/}" ]] && break
  echo "[$(date -Is)] waiting for exclusive GPU ownership: ${compute_owners//$'\n'/,}"
  sleep 30
done

if ROOT_DIR="$ROOT_DIR" DRM_REMOTE_BASE="$REMOTE_BASE" \
  PYTHON_BIN="$PYTHON_BIN" DRM_ARC15_ATTACK_OUTPUT_ROOT="$OUTPUT_ROOT" \
  DRM_ARC15_ATTACK_ALLOW_QUEUE_ROOT=1 \
  DRM_ARC15_ATTACK_AUTHORIZED=1 bash "$RUNNER" \
  && [[ -e "$OUTPUT_ROOT/COMPLETE" && -s "$OUTPUT_ROOT/completion.json" ]]; then
  echo "[$(date -Is)] ARC1.5 attack-replication completion contract satisfied"
  exit 0
fi
block_forever BLOCKED_EXPERIMENT_FAILURE \
  "ARC1.5 attack-replication runner exited without valid COMPLETE"
