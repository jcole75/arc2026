#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
QUEUE_STAMP="${QUEUE_STAMP:-$(date +%Y%m%d_%H%M%S)}"

cd "$ROOT_DIR"

for repeat in 1 2; do
  printf '[%s] Starting fixed holdout30 baseline/diffmap repeat %s/2.\n' \
    "$(date -Is)" "$repeat"
  env \
    SWEEP_STAMP="${QUEUE_STAMP}_repeat${repeat}" \
    SWEEP_CASES=baseline,diffmap \
    bash scripts/run_codet5_arc2_holdout30_component_sweep_20000_10000_20260716.sh
done

printf '[%s] Both fixed holdout30 baseline/diffmap repeats completed.\n' "$(date -Is)"
