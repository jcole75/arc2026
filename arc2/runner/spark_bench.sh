#!/bin/bash
# Run NVARC pipeline benchmark on a DGX Spark (or any aarch64+CUDA box).
# Assumes:
#   - venv at ~/arc2-venv with torch + flash-attn + unsloth installed
#   - ~/arc2/runner/{arc_loader,arc_solver,arc_decoder,local_starter}.py exist
#   - ~/arc2/data/_kaggle_input/arc-prize-2025/arc-agi_evaluation_challenges.json
#   - ~/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1/*.safetensors
# Patches arc_solver.py paths from the 4090's repo path → ~/arc2/.
# Then runs `local_starter --tasks <id>` and reports wall time.
set -e

cd ~/arc2

# Path patch (idempotent): /home/son/GitHub/autoresearch-arena/arc2/ -> /home/son/arc2/
sed -i 's|/home/son/GitHub/autoresearch-arena/arc2/|/home/son/arc2/|g' runner/arc_solver.py runner/local_starter.py runner/score_outputs.py runner/build_eval_bundle.py 2>/dev/null || true

# CUDA library paths for flash-attn / torch on aarch64
TORCH_LIB="$(~/arc2-venv/bin/python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
CUDA_LIBS="$(find ~/arc2-venv/lib/python3.12/site-packages/nvidia -name lib -type d 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="${TORCH_LIB}:${CUDA_LIBS}/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH}"
# Triton needs LIBRARY_PATH at compile time to find libcuda.so.1 (driver lib).
export LIBRARY_PATH="${TORCH_LIB}:${CUDA_LIBS}/usr/lib/aarch64-linux-gnu:${LIBRARY_PATH}"
# Triton's gcc invocation needs Python.h + pyconfig.h. Sparks lack python3.12-dev
# system pkg (no sudo); we extracted the .deb under ~/python-headers/. The arch
# pyconfig.h lives in a multiarch subdir; gcc needs the parent on its path so
# the `<aarch64-linux-gnu/python3.12/pyconfig.h>` include in Python.h resolves.
export CPATH="${HOME}/python-headers/usr/include/python3.12:${HOME}/python-headers/usr/include:${CPATH}"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export UNSLOTH_DISABLE_STATISTICS=1
export CUDA_VISIBLE_DEVICES=0

TASK="${1:-0934a4d8}"
WALL="${2:-1800}"

echo "[spark_bench] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[spark_bench] task=$TASK wall=${WALL}s"
echo "[spark_bench] outputs → ~/arc2/data/_kaggle_inference_outputs"

# Clear any previous outputs for fair timing
rm -rf ~/arc2/data/_kaggle_inference_outputs
mkdir -p ~/arc2/data/_kaggle_inference_outputs

PYTHONPATH=~/arc2 ~/arc2-venv/bin/python3 -m runner.local_starter \
  --tasks "$TASK" --wall-clock-seconds "$WALL"
