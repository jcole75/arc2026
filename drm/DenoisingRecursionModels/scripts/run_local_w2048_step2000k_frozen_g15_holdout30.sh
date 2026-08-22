#!/usr/bin/env bash
set -euo pipefail

# Compatibility shim for the already-running serialized queue command. The
# user corrected the control from 2.0M to the original 1.6M checkpoint after
# the 2.05M arm had started, so this queued path now forwards to that control.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
echo "[$(date -Is)] 2.0M control superseded; forwarding queue to W2048 1.6M"
exec "$ROOT/scripts/run_local_w2048_step1600k_frozen_g15_holdout30.sh"
