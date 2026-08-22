#!/usr/bin/env bash
set -euo pipefail

# Terminal queue handoff for the small cell-local-credit screen. Waiting on the
# joined self-reset diagnostic avoids racing either the conjoint/RL chain or
# the scheduler/signal-rich chain for the only GH200.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_token_exact_small_conflict_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_token_exact_small_conflict_20260810}"
PREDECESSOR="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_conjoint50k_self_reset_suffix_diagnostic_20260810/SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE}"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/queue.lock"
flock -n 9 || { echo "another token-exact queue monitor owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/queue.log") 2>&1

while ! test -f "$PREDECESSOR"; do
  echo "[$(date -Is)] waiting for unique queue predecessor: $PREDECESSOR"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] CUDA compute process present after predecessor; waiting"
  sleep 30
done

cd "$ROOT"
exec bash scripts/run_gh200_w2048_token_exact_small_conflict_screen.sh
