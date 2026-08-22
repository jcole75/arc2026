#!/usr/bin/env bash
set -euo pipefail

# Recovery monitor for a full-confirmation process started before the separate
# GPU-complete marker was added to its launcher.
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_rl_clean_tail_full_confirmation_20260811}"

declare -A STEPS=(
  [topd_transfer_1e6_step25]=25
  [dopsd_symmetric_jsd_step125]=125
  [clean_tail05]=6250
  [clean_tail20]=6250
)

while true; do
  complete=1
  for arm in "${!STEPS[@]}"; do
    path="$RUN_ROOT/evals/$arm/airv32/step_${STEPS[$arm]}/metrics.json"
    test -s "$path" || { complete=0; break; }
    "$PY" - "$path" <<'PY_VALIDATE' >/dev/null || { complete=0; break; }
import collections,json,sys
from pathlib import Path
p=Path(sys.argv[1]); x=json.load(open(p)); m=x['metrics']
for key in ('ARC/pass@1','ARC/pass@2','ARC/pass@5','ARC/pass@10','ARC/pass@32'):
    assert key in m
q=json.load(open(p.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
assert len(q)==272
assert collections.Counter(row['task_group'] for row in q)=={
    'arc15_hard100':100,'arc2_full120':172,
}
PY_VALIDATE
  done
  if test "$complete" -eq 1; then
    touch "$RUN_ROOT/GPU_EVALUATIONS_COMPLETE"
    echo "[$(date -Is)] all full-confirmation GPU evaluations validated; handoff released"
    exit 0
  fi
  sleep 30
done
