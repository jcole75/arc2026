#!/usr/bin/env bash
set -euo pipefail

# Higher-batch controlled screen for two dense-preserving priors:
# true 2-D local contrast and immutable input canvas-category retention.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export DRM_MEMORY_ARMS="${DRM_MEMORY_ARMS:-dense dense_local_contrast dense_local_contrast_permuted dense_local_contrast_flat dense_input_shape dense_input_shape_eos dense_input_shape_interior}"
export DRM_MEMORY_OUTPUT_ROOT="${DRM_MEMORY_OUTPUT_ROOT:-$ROOT_DIR/results/dense_spatial_shape_screen}"
export DRM_MEMORY_EXPERIMENT_ID="${DRM_MEMORY_EXPERIMENT_ID:-arc1easy24_b384_seed0_dense_spatial_shape_v1}"
export DRM_MEMORY_BATCHES="${DRM_MEMORY_BATCHES:-384 448 512}"
export DRM_MEMORY_MECHANICS_BATCH="${DRM_MEMORY_MECHANICS_BATCH:-384}"
export DRM_MEMORY_EVAL_BATCH="${DRM_MEMORY_EVAL_BATCH:-256}"
export DRM_MEMORY_STAGE1_STEPS="${DRM_MEMORY_STAGE1_STEPS:-1000}"
export DRM_MEMORY_STAGE2_STEPS="${DRM_MEMORY_STAGE2_STEPS:-4000}"

exec "$ROOT_DIR/scripts/run_dense_prior_architecture_screen.sh" "$@"
