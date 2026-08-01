#!/usr/bin/env bash
set -euo pipefail

# Queue the spatial/shape screen after an existing GH200 tmux workload. A
# measured throughput/memory gate must pass before the 1k/4k training stages.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WAIT_SESSION="${DRM_SPATIAL_SHAPE_WAIT_SESSION:-dense_highbatch_4k}"
OUTPUT_ROOT="${DRM_SPATIAL_SHAPE_OUTPUT_ROOT:-$ROOT_DIR/results/dense_spatial_shape_queued}"
SPEED_ROOT="${DRM_SPATIAL_SHAPE_SPEED_ROOT:-${OUTPUT_ROOT}_speed}"
SPEED_TAG="${DRM_SPATIAL_SHAPE_SPEED_TAG:-gh200_spatial_shape_v1}"
EXPERIMENT_ID="${DRM_SPATIAL_SHAPE_EXPERIMENT_ID:-arc1easy24_b384_seed0_dense_spatial_shape_v1}"
ARMS="${DRM_SPATIAL_SHAPE_ARMS:-dense dense_local_contrast dense_local_contrast_permuted dense_local_contrast_flat dense_input_shape dense_input_shape_eos dense_input_shape_interior}"

while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep 15
done

mkdir -p "$OUTPUT_ROOT" "$SPEED_ROOT"

export DRM_MEMORY_ARMS="$ARMS"
export DRM_MEMORY_BATCHES="${DRM_MEMORY_BATCHES:-384 448 512}"
export DRM_MEMORY_SPEED_TAG="$SPEED_TAG"
export DRM_MEMORY_OUTPUT_ROOT="$SPEED_ROOT"
bash "$ROOT_DIR/scripts/run_dense_spatial_shape_screen_gh200.sh" speed \
  >"$SPEED_ROOT/speed.runner.log" 2>&1

SUMMARY="$SPEED_ROOT/speed/$SPEED_TAG/summary.tsv"
awk -F $'\t' '
  NR > 1 && $2 == 384 {
    count += 1
    status[count] = $3
    throughput[count] = $9 + 0
    headroom[count] = $17 + 0
    if ($1 == "dense") {
      dense = $9 + 0
    }
  }
  END {
    if (count != 7 || dense <= 0) {
      exit 2
    }
    for (row = 1; row <= count; row += 1) {
      if (
        status[row] != "ok"
        || throughput[row] < 0.97 * dense
        || headroom[row] < 0.10
      ) {
        exit 3
      }
    }
  }
' "$SUMMARY"

export DRM_MEMORY_OUTPUT_ROOT="$OUTPUT_ROOT"
export DRM_MEMORY_EXPERIMENT_ID="$EXPERIMENT_ID"
export DRM_MEMORY_MECHANICS_BATCH="${DRM_MEMORY_MECHANICS_BATCH:-384}"
export DRM_MEMORY_EVAL_BATCH="${DRM_MEMORY_EVAL_BATCH:-256}"
export DRM_MEMORY_STAGE1_STEPS="${DRM_MEMORY_STAGE1_STEPS:-1000}"
export DRM_MEMORY_STAGE2_STEPS="${DRM_MEMORY_STAGE2_STEPS:-4000}"
export DRM_MEMORY_RUN_EVAL="${DRM_MEMORY_RUN_EVAL:-1}"
export DRM_MEMORY_RUN_LIVE_EVAL="${DRM_MEMORY_RUN_LIVE_EVAL:-1}"

bash "$ROOT_DIR/scripts/run_dense_spatial_shape_screen_gh200.sh" mechanics250 \
  >"$OUTPUT_ROOT/stage1000.runner.log" 2>&1
bash "$ROOT_DIR/scripts/run_dense_spatial_shape_screen_gh200.sh" pilot1000 \
  >"$OUTPUT_ROOT/stage4000.runner.log" 2>&1
