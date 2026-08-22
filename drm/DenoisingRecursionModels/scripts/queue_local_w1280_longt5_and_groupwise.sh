#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
BASELINE_RUN="${DRM_BASELINE_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_vs_longt5_step1650k_holdout30_20260820}"
QUEUE_RUN="${DRM_QUEUE_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_vs_longt5_queue_20260820}"
LONG="$EXT/arc2026-models/drm/w1280_longt5_step1650000_20260820/step_1650000"
LONGT5="$EXT/arc2026-models/longt5_large_layerdo_gcs_20260816/model.safetensors"
LONG_SHA256=defbf77c136e25d28f24f2e4691618a6bd0526e73d4c96144de349b0fe9e1a0b
LONGT5_SHA256=75e4848a4882d4770524e58f6bb6d58fbd6dae422212d9b877359bab3d35a474

mkdir -p "$QUEUE_RUN"
exec 9>"$QUEUE_RUN/queue.lock"
flock -n 9 || exit 0
rm -f "$QUEUE_RUN/FAILED" "$QUEUE_RUN/COMPLETE"
printf '%s\n' "$(date --iso-8601=seconds)" >"$QUEUE_RUN/STARTED"
exec > >(tee -a "$QUEUE_RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date --iso-8601=seconds)" "$status" >"$QUEUE_RUN/FAILED"; exit "$status"' ERR

PLAIN_METRICS_PATH_FILE="$BASELINE_RUN/w1280_plain/metrics_path.txt"
echo "[$(date --iso-8601=seconds)] waiting for plain W1280 baseline metrics"
while [[ ! -s "$PLAIN_METRICS_PATH_FILE" ]]; do
  if [[ -e "$BASELINE_RUN/FAILED" ]]; then
    echo "plain baseline failed" >&2
    exit 1
  fi
  sleep 30
done
plain_metrics="$(<"$PLAIN_METRICS_PATH_FILE")"
test -s "$plain_metrics"

echo "[$(date --iso-8601=seconds)] waiting for verified LongT5 artifacts"
until [[ -s "$LONG" && -s "$LONGT5" ]] \
  && printf '%s  %s\n' "$LONG_SHA256" "$LONG" | sha256sum --check --status \
  && printf '%s  %s\n' "$LONGT5_SHA256" "$LONGT5" | sha256sum --check --status; do
  sleep 30
done

echo "[$(date --iso-8601=seconds)] starting LongT5+W1280 sized baseline"
env DRM_EVAL_ARMS=longt5 DRM_RUN_ROOT="$BASELINE_RUN" \
  bash "$ROOT/scripts/run_local_w1280_vs_longt5_latest_holdout30_eval.sh"

echo "[$(date --iso-8601=seconds)] starting matched best-groupwise comparison"
bash "$ROOT/scripts/run_local_w1280_vs_longt5_best_groupwise_holdout30.sh"

touch "$QUEUE_RUN/COMPLETE"
echo "[$(date --iso-8601=seconds)] queue complete"
