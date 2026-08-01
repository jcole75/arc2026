#!/usr/bin/env bash
set -euo pipefail

# Dense-path information-prior screen on the historical ARC-1 easy24 subset.
# This is a narrow preset over the source-matched ClockFiLM-memory harness so
# timing, 250-step mechanics, 1,000-step resume, and evaluation remain directly
# comparable to the previous dense 4/5/6 result.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export DRM_MEMORY_ARMS="${DRM_MEMORY_ARMS:-dense dense_grid_rope dense_edit_prior dense_edit_observed_only dense_edit_identity_copy dense_fusion_control dense_fusion}"
export DRM_MEMORY_OUTPUT_ROOT="${DRM_MEMORY_OUTPUT_ROOT:-$ROOT_DIR/results/dense_prior_architecture_screen_20260728}"
export DRM_MEMORY_EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-arc1easy24_b88_seed0_dense_prior_v1}"
export DRM_MEMORY_MECHANICS_BATCH="${DRM_MEMORY_MECHANICS_BATCH:-88}"
export DRM_MEMORY_EVAL_BATCH="${DRM_MEMORY_EVAL_BATCH:-256}"
export DRM_MEMORY_BATCHES="${DRM_MEMORY_BATCHES:-128 192 256 320 384 448 512}"

exec "$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh" "$@"
