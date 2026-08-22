#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
RUN2050="${DRM_RUN2050:-$EXT/arc2026-runs/drm_w2048_standard_continuation_step2050k_frozen_g15x3500_holdout30_20260820}"
RUN1600="${DRM_RUN1600:-$EXT/arc2026-runs/drm_w2048_step1600k_frozen_g15x3500_holdout30_control_20260820}"
RUN="${DRM_FRONTIER_RUN_ROOT:-$EXT/arc2026-runs/drm_w2048_2050k_vs1600k_matched_inference_frontier_20260820}"
WAIT_SECONDS="${DRM_WAIT_SECONDS:-60}"

mkdir -p "$RUN"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "matched inference frontier is already queued or running"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

blocked() {
  local status=$?
  trap - ERR INT TERM
  printf '[%s] blocked status=%s\n' "$(date -Is)" "$status" > "$RUN/BLOCKED"
  exit "$status"
}
trap blocked ERR INT TERM

test -x "$PY"
test -s "$ROOT/scripts/run_w2048_matched_inference_frontier.py"
test -s "$ROOT/scripts/materialize_nested_airv_prefixes.py"

while test ! -f "$RUN2050/COMPLETE" || test ! -f "$RUN1600/COMPLETE"; do
  printf '[%s] queued: 2.05M_complete=%s 1.6M_complete=%s\n' \
    "$(date -Is)" "$(test -f "$RUN2050/COMPLETE" && echo yes || echo no)" \
    "$(test -f "$RUN1600/COMPLETE" && echo yes || echo no)"
  sleep "$WAIT_SECONDS"
done

idle_polls=0
while (( idle_polls < 2 )); do
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; then
    idle_polls=0
    printf '[%s] base runs complete; waiting for the 3090 to become idle\n' "$(date -Is)"
  else
    idle_polls=$((idle_polls + 1))
  fi
  (( idle_polls >= 2 )) || sleep 15
done

rm -f "$RUN/BLOCKED"
printf '[%s] starting matched W2048 inference frontier\n' "$(date -Is)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export DISABLE_COMPILE=1
export PYTHONHASHSEED=0
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

"$PY" -u scripts/run_w2048_matched_inference_frontier.py \
  --run-root "$RUN" \
  --repo "$ROOT" \
  --python "$PY" \
  --run-2050 "$RUN2050" \
  --run-1600 "$RUN1600" \
  --eval-batch 32 \
  --eval-seed 20260820

printf '[%s] matched W2048 inference frontier complete\n' "$(date -Is)"
