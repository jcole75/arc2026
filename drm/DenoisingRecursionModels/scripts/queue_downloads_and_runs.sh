#!/usr/bin/env bash
set -euo pipefail

# Sequential Master Orchestrator:
# Step A: Wait for Width-1280 Step 900k Download -> Run Dynamic Eval
# Step B: Wait for Width-2048 Step 1450k Download -> Run Dynamic Sweeps

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W1280_VALIDATED="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_900000.VALIDATED"
W2048_VALIDATED="/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic/step_1450000.VALIDATED"

cd "$ROOT"

echo "[$(date -Is)] Master Orchestrator: Waiting for Width-1280 Step 900k download..."
until [[ -f "$W1280_VALIDATED" ]]; do
  sleep 10
done

echo "[$(date -Is)] Width-1280 Step 900k Download Validated! Launching Dynamic Evaluation..."
"$ROOT/scripts/run_w1280_step900k_winning_dynamic_eval.sh"

echo "[$(date -Is)] Master Orchestrator: Waiting for Width-2048 Step 1450k download..."
until [[ -f "$W2048_VALIDATED" ]]; do
  sleep 10
done

echo "[$(date -Is)] Width-2048 Step 1450k Download Validated! Launching Dynamic Sweeps..."
"$ROOT/scripts/run_w2048_step1450k_dynamic_online_sweeps.sh"

echo "=========================================================================="
echo "Master Orchestrator Pipeline Fully Completed!"
echo "=========================================================================="
touch "/media/jcole75/8T/arc2026-runs/MASTER_PIPELINE_COMPLETE"
