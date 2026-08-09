#!/usr/bin/env bash
set -euo pipefail

# Master Orchestrator for Latest Milestone Checkpoints (W1280 Step 1.0M & W2048 Step 1.525M)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W1280_VALIDATED="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_1000000.VALIDATED"
W2048_VALIDATED="/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic/step_1525000.VALIDATED"

cd "$ROOT"

chmod +x "$ROOT/scripts/run_w1280_step1000k_winning_dynamic_eval.sh"
chmod +x "$ROOT/scripts/run_w2048_step1525k_winning_dynamic_eval.sh"

echo "[$(date -Is)] Master Orchestrator: Triggering downloads for W1280 Step 1.0M and W2048 Step 1.525M..."
/home/jcole75/arc2026/work/lambda/download_w1280_step1000k.sh &
/home/jcole75/arc2026/work/lambda/download_w2048_edit_elastic_step1525k.sh &

echo "[$(date -Is)] Master Orchestrator: Waiting for Width-1280 Step 1.0M download validation..."
until [[ -f "$W1280_VALIDATED" ]]; do
  sleep 10
done

echo "[$(date -Is)] Width-1280 Step 1.0M Validated! Launching Dynamic Evaluation..."
"$ROOT/scripts/run_w1280_step1000k_winning_dynamic_eval.sh"

echo "[$(date -Is)] Master Orchestrator: Waiting for Width-2048 Step 1.525M download validation..."
until [[ -f "$W2048_VALIDATED" ]]; do
  sleep 10
done

echo "[$(date -Is)] Width-2048 Step 1.525M Validated! Launching Dynamic Evaluation..."
"$ROOT/scripts/run_w2048_step1525k_winning_dynamic_eval.sh"

echo "=========================================================================="
echo "Master Latest Milestones Pipeline Fully Completed!"
echo "=========================================================================="
touch "/media/jcole75/8T/arc2026-runs/MASTER_MILESTONE_EVALS_COMPLETE"
