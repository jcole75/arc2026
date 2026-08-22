#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holder_static_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN="${DRM_RUN:-$BASE/runs/drm_w2048_holderpo_static_p2_replication_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$RUN/HOLDER_STATIC_REPLICATION_TERMINAL}"
ARC32="$RUN/eval_airv32/step_50/evaluators/ARC"
ARC128="$RUN/eval_airv128/step_50/evaluators/ARC"
OUT="$RUN/analysis/airv_prefix_consistency"
DATA32="${DRM_AIRV32_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
DATA128="${DRM_AIRV128_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for completed Holder AIRV-128 evaluation"
  sleep 60
done
for path in "$ARC32/../../metrics.json" "$ARC128/view_diagnostics.json" \
  "$ARC128/candidate_diagnostics.json" "$DATA32/identifiers.json" \
  "$DATA128/identifiers.json"; do
  test -s "$path" || { echo "missing Holder prefix-audit input: $path" >&2; exit 1; }
done
mkdir -p "$OUT"
exec 9>"$OUT/launcher.lock"
flock -n 9 || { echo "another Holder prefix audit owns the lock"; exit 0; }
exec > >(tee -a "$OUT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"

bash -n scripts/run_w2048_holder_replication_prefix_audit_when_complete.sh
"$PY" -m py_compile scripts/replay_arc_airv_prefixes.py \
  scripts/audit_airv_prefix_consistency.py
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_replay_arc_airv_prefixes.py \
  tests/test_audit_airv_prefix_consistency.py \
  tests/test_w2048_holder_replication_prefix_audit_launcher.py

"$PY" scripts/replay_arc_airv_prefixes.py \
  --view-diagnostics "$ARC128/view_diagnostics.json" \
  --candidate-diagnostics "$ARC128/candidate_diagnostics.json" \
  --prefix-budgets 32 128 --pass-k 1 2 5 10 32 \
  --output "$OUT/prefix_replay.json"
"$PY" scripts/audit_airv_prefix_consistency.py \
  --replay "$OUT/prefix_replay.json" \
  --standalone-metrics "$ARC32/../../metrics.json" --budget 32 \
  --standalone-data "$DATA32" --maximum-data "$DATA128" \
  --output "$OUT/audit.json"
touch "$OUT/HOLDER_AIRV_PREFIX_CONSISTENCY_COMPLETE"
echo "[$(date -Is)] Holder replication AIRV prefix consistency audit complete"
