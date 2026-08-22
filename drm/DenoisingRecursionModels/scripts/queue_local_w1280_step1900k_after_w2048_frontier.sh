#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
FRONTIER="${DRM_PREDECESSOR_ROOT:-$EXT/arc2026-runs/drm_w2048_2050k_vs1600k_matched_inference_frontier_20260820}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_second_epoch_edit_elastic_step1900k_frozen_g15x3500_holdout30_20260821}"
WAIT_SECONDS="${DRM_WAIT_SECONDS:-60}"

mkdir -p "$RUN"
exec 9>"$RUN/queue.lock"
flock -n 9 || { echo "W1280 step-1.9M evaluation is already queued or running"; exit 0; }
exec > >(tee -a "$RUN/queue.log") 2>&1

blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] queue blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/QUEUE_BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

test -x "$ROOT/scripts/run_local_w1280_step1900k_edit_elastic_frozen_g15_holdout30.sh"
while test ! -f "$FRONTIER/COMPLETE" && test ! -f "$FRONTIER/BLOCKED"; do
  printf '[%s] queued behind W2048 inference frontier\n' "$(date -Is)"
  sleep "$WAIT_SECONDS"
done

idle_polls=0
while (( idle_polls < 2 )); do
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; then
    idle_polls=0
    printf '[%s] waiting for the RTX 3090 to become idle\n' "$(date -Is)"
  else
    idle_polls=$((idle_polls + 1))
  fi
  (( idle_polls >= 2 )) || sleep 15
done

rm -f "$RUN/QUEUE_BLOCKED"
printf '[%s] starting W1280 step-1.9M frozen g15x3500 evaluation\n' "$(date -Is)"
exec "$ROOT/scripts/run_local_w1280_step1900k_edit_elastic_frozen_g15_holdout30.sh"
