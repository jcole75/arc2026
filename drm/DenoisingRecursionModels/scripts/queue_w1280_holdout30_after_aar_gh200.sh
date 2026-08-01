#!/usr/bin/env bash
set -Eeuo pipefail

PREDECESSOR="${DRM_W1280_H30_PREDECESSOR:-aar_arc15_replication_after_elastic}"
SESSION="${DRM_W1280_H30_SESSION:-w1280_holdout30_factorial_after_aar}"
ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUTPUT_ROOT="${DRM_W1280_H30_OUTPUT_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/w1280_holdout30_elastic_aar_noise_20260731}"
PREDECESSOR_ROOT="${DRM_W1280_H30_PREDECESSOR_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/aar_attack_arc15_hard10_replication_w1024_20260731}"

hold_blocker() {
  local reason="$1"
  mkdir -p "$OUTPUT_ROOT"
  printf '[%s] %s\n' "$(date -Is)" "$reason" | tee -a "$OUTPUT_ROOT/BLOCKED"
  while true; do sleep 3600; done
}

while tmux has-session -t "$PREDECESSOR" 2>/dev/null; do
  printf '[%s] waiting for predecessor=%s\n' "$(date -Is)" "$PREDECESSOR"
  sleep 60
done
[[ -e "$PREDECESSOR_ROOT/COMPLETE" ]] || hold_blocker \
  "predecessor exited without valid COMPLETE: $PREDECESSOR_ROOT"
[[ -s "$PREDECESSOR_ROOT/completion.json" ]] || hold_blocker \
  "predecessor exited without completion.json: $PREDECESSOR_ROOT"
python3 - "$PREDECESSOR_ROOT/completion.json" <<'PY' || hold_blocker \
  "predecessor completion.json is invalid: $PREDECESSOR_ROOT"
import json
import sys

payload = json.load(open(sys.argv[1]))
assert payload.get("schema_version") == 1
assert payload.get("status") == "complete"
PY
[[ ! -e "$OUTPUT_ROOT/BLOCKED" ]] || hold_blocker \
  "holdout30 root already BLOCKED: $OUTPUT_ROOT"
export DRM_W1280_H30_AUTHORIZED=1
export DRM_W1280_H30_OUTPUT_ROOT="$OUTPUT_ROOT"
set +e
"$ROOT_DIR/scripts/run_w1280_holdout30_elastic_aar_noise_gh200.sh"
status=$?
set -e
(( status == 0 )) || hold_blocker "holdout30 experiment failed status=$status"
[[ -e "$OUTPUT_ROOT/COMPLETE" ]] || hold_blocker \
  "holdout30 experiment exited without COMPLETE"
