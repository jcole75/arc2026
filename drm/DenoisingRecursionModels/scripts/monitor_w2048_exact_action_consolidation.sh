#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:?DRM_ROOT is required}"
RUN="${DRM_RUN_ROOT:?DRM_RUN_ROOT is required}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"

while ! test -f "$RUN/EXACT_ACTION_RL_TERMINAL" \
  || ! test -f "$RUN/EXACT_REPLAY_GUARD_COMPLETE" \
  || ! test -f "$RUN/postselection_checkpoint_cleanup.json"; do
  echo "[$(date -Is)] waiting_for_exact_action_terminal_guard_and_cleanup"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
"$PY" scripts/consolidate_w2048_exact_action_results.py --run-root "$RUN"
test -s "$RUN/consolidated_summary.json"
test -s "$RUN/consolidated_table.md"
touch "$RUN/EXACT_ACTION_CONSOLIDATION_COMPLETE"
echo "[$(date -Is)] exact_action_consolidation_complete"
