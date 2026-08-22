#!/usr/bin/env bash
set -euo pipefail

# Recover the already-running decoder screen from its stale terminal
# candidate_count==33 assertion. Evaluation arms are never interrupted. Once
# every artifact exists and the original session exits, the fail-closed Python
# validator reconstructs pass@K and releases the serialized local queue.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_tau_budget_decoder_screen_20260809}"
ORIGINAL_SESSION="${DRM_ORIGINAL_SESSION:-drm_w2048_tau_budget_decoder_screen_20260809}"

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
test -x "$PY"
test -s "$ROOT/scripts/summarize_tau_budget_decoder_screen.py"
mkdir -p "$RUN"
exec 9>"$RUN/summary_monitor.lock"
flock -n 9 || { echo "another tau summary monitor owns the lock"; exit 0; }
exec > >(tee -a "$RUN/summary_monitor.log") 2>&1

while true; do
  metrics_count="$(find "$RUN/evals" -type f -name metrics.json 2>/dev/null | wc -l)"
  candidate_count="$(find "$RUN/evals" -type f -name candidate_diagnostics.json 2>/dev/null | wc -l)"
  echo "[$(date -Is)] waiting for tau arms metrics=$metrics_count/16 candidates=$candidate_count/16"
  if test "$metrics_count" -eq 16 && test "$candidate_count" -eq 16; then
    break
  fi
  sleep 60
done

while tmux has-session -t "$ORIGINAL_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] all arms exist; waiting for original launcher to exit"
  sleep 15
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
"$PY" scripts/summarize_tau_budget_decoder_screen.py "$RUN"
test -s "$RUN/summary.json"
test -f "$RUN/TAU_BUDGET_SUMMARY_VALIDATED"
touch "$RUN/TAU_BUDGET_SCREEN_COMPLETE"
echo "[$(date -Is)] validated tau-budget decoder screen complete"
