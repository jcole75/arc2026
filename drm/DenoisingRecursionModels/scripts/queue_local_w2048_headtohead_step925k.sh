#!/usr/bin/env bash
set -euo pipefail

CURRENT_COMPLETE=/media/jcole75/8T/arc2026-runs/drm_w2048_step850k_plus40kex_airv300_20260801/COMPLETE
MODEL_ROOT=/media/jcole75/8T/arc2026-models/drm/w2048_headtohead_from900k_20260801
ROOT=/home/jcole75/arc2026/drm/DenoisingRecursionModels

echo "[$(date -Is)] waiting for current continuation and both validated step-925k downloads"
until [[ -f "$CURRENT_COMPLETE" && -f "$MODEL_ROOT/control/VALIDATED" && -f "$MODEL_ROOT/edit_elastic/VALIDATED" ]]; do
  sleep 30
done
echo "[$(date -Is)] prerequisites complete; starting step-925k head-to-head"
cd "$ROOT"
exec bash scripts/run_local_w2048_headtohead_step925k_airv300.sh
