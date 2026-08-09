#!/usr/bin/env bash
set -euo pipefail

# Queued script: Wait for width-1280 step 775k evaluation pipeline to complete, then run 3-way GRPO advantage ablation.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

W1280_RUN_DIR="/media/jcole75/8T/arc2026-runs/drm_w1280_step775k_airv8_select128_20260805"
SENTINEL="$W1280_RUN_DIR/AIRV8_SELECT_AIRV128_COMPLETE"

echo "Waiting for width-1280 step 775k evaluation pipeline to complete: $SENTINEL ..."
while [[ ! -f "$SENTINEL" ]]; do
  sleep 15
done

echo "[$(date -Is)] Width-1280 evaluation pipeline complete! Launching 3-Way GRPO Advantage Ablation Study..."
"$ROOT/scripts/run_local_advantage_vs_bundle_ablation.sh"
