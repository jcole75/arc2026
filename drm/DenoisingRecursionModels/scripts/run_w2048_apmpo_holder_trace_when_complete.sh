#!/usr/bin/env bash
set -euo pipefail

# CPU-only companion for an already-running HolderPO screen.  It waits for
# every prespecified trace, then emits the paper-equation schedule diagnostic.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holderpo_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
EXPECTED_STEPS="${DRM_HOLDER_STEPS:-50}"
ARMS=(geometric_p0 static_p2 linear_p2_m2)

cd "$ROOT"
export PYTHONPATH="$ROOT"

while true; do
  complete=1
  status=()
  for arm in "${ARMS[@]}"; do
    trace="$RUN_ROOT/arms/$arm/training_metrics.jsonl"
    rows=0
    test ! -f "$trace" || rows="$(wc -l < "$trace")"
    status+=("$arm=$rows/$EXPECTED_STEPS")
    test "$rows" -eq "$EXPECTED_STEPS" || complete=0
  done
  if test "$complete" -eq 1; then break; fi
  echo "[$(date -Is)] waiting for Holder traces: ${status[*]}"
  sleep 60
done

"$PY" scripts/analyze_apmpo_holder_trace.py \
  --run-root "$RUN_ROOT" --expected-steps "$EXPECTED_STEPS" \
  --output "$RUN_ROOT/apmpo_trace_diagnostic.json"
"$PY" - "$RUN_ROOT/apmpo_trace_diagnostic.json" "$EXPECTED_STEPS" <<'PY'
import json, sys
payload=json.load(open(sys.argv[1])); expected=int(sys.argv[2])
assert payload['diagnostic_only'] is True
assert payload['optimizer_updates']==0
assert payload['reward_source']=='decoded_exact_binary_batch_mean'
assert set(payload['arms'])=={'geometric_p0','static_p2','linear_p2_m2'}
assert all(row['complete'] and row['rows']==expected for row in payload['arms'].values())
PY
touch "$RUN_ROOT/APMPO_TRACE_DIAGNOSTIC_COMPLETE"
echo "[$(date -Is)] APMPO Holder trace diagnostic complete"
