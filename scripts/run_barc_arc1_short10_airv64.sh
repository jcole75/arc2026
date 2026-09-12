#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mountpoint -q /media/jcole75/8T
export HF_HOME=/media/jcole75/8T/arc2026-cache/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_DATASETS_CACHE=/media/jcole75/8T/arc2026-cache/huggingface-datasets
export TORCH_HOME=/media/jcole75/8T/arc2026-cache/torch
export TORCHINDUCTOR_CACHE_DIR=/media/jcole75/8T/arc2026-cache/barc-torchinductor
export VLLM_CACHE_ROOT=/media/jcole75/8T/arc2026-cache/barc-vllm
export XDG_CACHE_HOME=/media/jcole75/8T/arc2026-cache/barc-xdg
export CUDA_CACHE_PATH=/media/jcole75/8T/arc2026-cache/barc-cuda
export TRITON_CACHE_DIR=/media/jcole75/8T/arc2026-cache/barc-triton
export TMPDIR=/media/jcole75/8T/arc2026-cache/tmp
export PYTHONPATH="/media/jcole75/8T/arc2026-models/barc/runtime-overlay:$ROOT"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
cd "$ROOT"
"$ROOT/.venv/bin/python" -u scripts/eval_barc_arc1_short10_airv64.py generate "$@"
if [[ "${BARC_GENERATE_ONLY:-0}" != 1 ]]; then
  "$ROOT/.venv/bin/python" -u scripts/eval_barc_arc1_short10_airv64.py score "$@"
fi
