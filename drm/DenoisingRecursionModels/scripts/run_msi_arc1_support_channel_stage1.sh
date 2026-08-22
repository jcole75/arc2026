#!/usr/bin/env bash
set -euo pipefail

# RTX 4070 Laptop 8 GiB preset: preserve optimizer batch 64 with gradient
# accumulation and run only the first controlled capacity comparison.
export WANDB_MODE=disabled
export DRM_EXTERNAL_ROOT=/mnt/d
export DRM_ARMS="control64 se128"
export DRM_TTT_BATCH_SIZE=16
export DRM_GRADIENT_ACCUMULATION_STEPS=4
export DRM_EVAL_BATCH_SIZE=128
export DRM_TTT_COMPILE=0
export DRM_EVAL_COMPILE=0
export PYTHON_BIN=/home/jcole75/arc2026/.venv/bin/python
export DRM_WORKER_LOG=/mnt/d/arc2026-runs/local_arc1_easy_support_channels_ttt2k_airv32_seed42/laptop_worker.log

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_local_arc1_support_channel_sweep.sh"
