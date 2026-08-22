#!/usr/bin/env bash
set -Eeuo pipefail

RUN="${DRM_RUN_ROOT:?DRM_RUN_ROOT is required}"
TRAIN_SESSION="${DRM_TRAIN_SESSION:?DRM_TRAIN_SESSION is required}"
INTERVAL="${DRM_GUARD_INTERVAL_SECONDS:-10}"
TOLERANCE="${DRM_REPLAY_TOLERANCE:-0.001}"

case "$INTERVAL" in
  ''|*[!0-9]*) echo "guard interval must be a positive integer" >&2; exit 2 ;;
esac
test "$INTERVAL" -gt 0

while ! test -f "$RUN/EXACT_ACTION_RL_TERMINAL"; do
  for arm in exact_augmented exact_augmented_dispo; do
    metrics="$RUN/arms/$arm/training_metrics.jsonl"
    test -f "$metrics" || continue
    if ! python3 - "$metrics" "$TOLERANCE" <<'PY_CHECK'
import json, math, sys
rows=[json.loads(line) for line in open(sys.argv[1]) if line.strip()]
tolerance=float(sys.argv[2])
for row in rows:
    value=float(row["rl/exact_augmented_behavior_delta_abs"])
    assert math.isfinite(value) and value <= tolerance, (row["step"], value)
PY_CHECK
    then
      python3 - "$metrics" "$RUN/EXACT_REPLAY_GUARD_FAILED.json" "$arm" "$TOLERANCE" <<'PY_FAILURE'
import json, sys
from pathlib import Path
rows=[json.loads(line) for line in open(sys.argv[1]) if line.strip()]
tolerance=float(sys.argv[4])
bad=[{"step":int(row["step"]),"error":float(row["rl/exact_augmented_behavior_delta_abs"])}
     for row in rows if float(row["rl/exact_augmented_behavior_delta_abs"])>tolerance]
Path(sys.argv[2]).write_text(json.dumps({"status":"failed","arm":sys.argv[3],
 "tolerance":tolerance,"violations":bad},indent=2,sort_keys=True)+"\n")
PY_FAILURE
      tmux send-keys -t "$TRAIN_SESSION" C-c || true
      exit 1
    fi
  done
  sleep "$INTERVAL"
done

test ! -f "$RUN/EXACT_REPLAY_GUARD_FAILED.json"
touch "$RUN/EXACT_REPLAY_GUARD_COMPLETE"
