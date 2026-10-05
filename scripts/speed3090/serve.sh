#!/bin/bash
# Launch vLLM 0.30 on the local RTX 3090 for the long-context throughput study (2026-10-04).
# usage: serve.sh <run_name> <model_dir> [extra vllm args...]; logs to /media/jcole75/8T/arc2026-runs/speed3090_20261004/<run_name>/
set -u
NAME=$1; MODEL=$2; shift 2
OUT=/media/jcole75/8T/arc2026-runs/speed3090_20261004/$NAME; mkdir -p $OUT
C=/media/jcole75/8T/arc2026-cache/vllm030-3090
export PATH=/home/jcole75/vllm030-3090-env/bin:/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH CUDA_HOME=/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages/nvidia/cu13
export NVCC_APPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
export LD_LIBRARY_PATH=/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export VLLM_CACHE_ROOT=$C/vllm TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor HF_HOME=$C/hf \
  HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$C/flashinfer CUDA_VISIBLE_DEVICES=0 VLLM_LOGGING_LEVEL=INFO
echo "$MODEL $*" > $OUT/cmd.txt; env | grep -E "^(ARC_|VLLM_|PYTORCH_)" >> $OUT/cmd.txt
exec /home/jcole75/vllm030-3090-env/bin/vllm serve "$MODEL" --host 127.0.0.1 --port 18090 --served-model-name q27 \
  --reasoning-parser qwen3 --generation-config vllm --language-model-only --no-enable-log-requests \
  "$@" > $OUT/server.log 2>&1
