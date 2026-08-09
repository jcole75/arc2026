#!/usr/bin/env bash
set -euo pipefail

# Queued script: Wait for 3-way advantage ablation to finish, then launch Step 1 Batch Size Sweep.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ABLATION_DIR="/media/jcole75/8T/arc2026-runs/drm_w2048_advantage_ablation_20260805"
SENTINEL="$ABLATION_DIR/ADVANTAGE_ABLATION_COMPLETE"

echo "Waiting for 3-way GRPO advantage ablation to complete: $SENTINEL ..."
while [[ ! -f "$SENTINEL" ]]; do
  sleep 15
done

echo "[$(date -Is)] Advantage ablation complete! Launching Step 1 Batch Size Sweep..."
"$ROOT/scripts/run_w1280_step1_batch_size_sweep.sh"
