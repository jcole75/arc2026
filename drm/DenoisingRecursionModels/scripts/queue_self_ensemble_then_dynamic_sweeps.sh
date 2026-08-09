#!/usr/bin/env bash
set -euo pipefail

# Sequential Chaining Script:
# Wait for 3-Seed Self-Ensemble Suite to complete ->
# Then run Dynamic Online Augmentation TTT Sweeps Pipeline (augment_train=true).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENSEMBLE_RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_self_ensemble_3seed_20260806"
SENTINEL="$ENSEMBLE_RUN/SELF_ENSEMBLE_COMPLETE"

echo "[$(date -Is)] Sequential Master: Waiting for 3-Seed Self-Ensemble Suite to finish ($SENTINEL)..."
while [[ ! -f "$SENTINEL" ]]; do
  sleep 30
done

echo "[$(date -Is)] 3-Seed Self-Ensemble Suite Complete! Launching Dynamic Online Augmentation Sweeps..."
"$ROOT/scripts/run_dynamic_online_aug_ttt_sweeps.sh"
