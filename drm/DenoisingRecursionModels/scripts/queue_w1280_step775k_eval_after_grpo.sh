#!/usr/bin/env bash
set -euo pipefail

# Queued orchestrator: Wait for active GRPO test to finish, download width-1280 step 775k checkpoint from Lambda, then run TTT & AIRV-8/128 evaluation suite.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GRPO_OUT_DIR="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1225k_generalized_grpo100_20260805"
SENTINEL="$GRPO_OUT_DIR/GENERALIZED_GRPO_TEST_COMPLETE"

echo "Waiting for Generalized GRPO test to complete: $SENTINEL ..."
while [[ ! -f "$SENTINEL" ]]; do
  sleep 15
done

echo "[$(date -Is)] Generalized GRPO test complete! Downloading width-1280 step 775k checkpoint from Lambda..."
/home/jcole75/arc2026/work/lambda/download_w1280_step775k.sh

echo "[$(date -Is)] Launching width-1280 step 775k evaluation suite..."
/home/jcole75/arc2026/drm/DenoisingRecursionModels/scripts/run_local_w1280_step775k_airv8_select128.sh
