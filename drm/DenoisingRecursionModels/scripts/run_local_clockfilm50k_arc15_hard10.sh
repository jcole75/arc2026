#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-data/drm/checkpoints/routed_loop_clockfilm_w512c2_50k_20260728/step_50000}"
DATA_PATH="${DRM_DATA_PATH:-/media/jcole75/8T/arc2026-data/drm/datasets/arc15_hard10_aug300}"
RUN_ROOT="${DRM_RUN_ROOT:-/media/jcole75/8T/arc2026-data/drm/evals/clockfilm50k_arc15_hard10_20260728}"
GPU_HOLD_FILE="${DRM_GPU_HOLD_FILE:-/media/jcole75/8T/arc2026-runs/holds/nvarc_qwen_hard11_eval.hold}"
EXPECTED_CHECKPOINT_SHA256="000e5ce3186651a3719b27845e4f5fb2c43723b1b6264a05254464fe5ff21516"

actual_checkpoint_sha256="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_checkpoint_sha256" != "$EXPECTED_CHECKPOINT_SHA256" ]]; then
  echo "Checkpoint SHA-256 mismatch: $actual_checkpoint_sha256" >&2
  exit 2
fi

# This queues safely behind the zero-shot AIRV diagnostic (or any other local
# CUDA job). The separate hold file prevents the older Qwen watcher from
# claiming the GPU during the handoff.
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q '[0-9]'; do
  echo "[clockfilm-hard10] $(date -Is) waiting for local GPU"
  sleep 15
done

mkdir -p "$RUN_ROOT"

# Hard10 has 40 support examples per logical epoch. The loader processes
# 1,000-epoch chunks and drops each chunk's partial batch. Twelve chunks
# provide 5,448 complete batches, then max_steps stops exactly at 5,000.
if DRM_PYTHON="$PYTHON" \
  DRM_EVAL_CONFIG_NAME=cfg_full_ttt_airv_support_w512_c2_routed_loop_option_clock_film_arc15_hard10_eval \
  DRM_TTT_BATCH_SIZE=88 \
  DRM_TTT_ADAPT_EPOCHS=12000 \
  DRM_TTT_MAX_STEPS=5000 \
  DRM_TTT_COMPILE=0 \
  DRM_TTT_RESUME=1 \
  DRM_EVAL_BATCH_SIZE=256 \
  DRM_ADAPT_DIR="$RUN_ROOT/adapted_ttt5000_b88_muon2e3" \
  DRM_EVAL_DIR="$RUN_ROOT/adapted_airv300_b256" \
  DRM_WANDB_MODE=disabled \
  bash "$ROOT/scripts/run_local_bounded_full_eval.sh" \
    "$CHECKPOINT" \
    "$DATA_PATH" \
    clockfilm50k_arc15hard10_ttt5k_airv300; then
  rm -f "$GPU_HOLD_FILE"
else
  echo "[clockfilm-hard10] failed; retaining GPU hold file for diagnosis" >&2
  exit 1
fi
