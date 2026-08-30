#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-vllm/vllm-openai:v0.27.1}"
MODEL_HOST_PATH="${MODEL_HOST_PATH:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4}"
MODEL_CONTAINER_PATH="/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
CONTAINER_NAME="${CONTAINER_NAME:-nemotron35-lightning-vllm}"
PORT="${PORT:-8000}"

if [[ ! -s "$MODEL_HOST_PATH/config.json" ]]; then
  echo "Missing model config: $MODEL_HOST_PATH/config.json" >&2
  exit 2
fi

sudo -n docker pull "$IMAGE"
sudo -n docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
exec sudo -n docker run --rm \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc host \
  --network host \
  -v "$MODEL_HOST_PATH:$MODEL_CONTAINER_PATH:ro" \
  "$IMAGE" \
  --model "$MODEL_CONTAINER_PATH" \
  --served-model-name nemotron-lightning-arc \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len "${MAX_MODEL_LEN:-65536}" \
  --max-num-seqs "${MAX_NUM_SEQS:-16}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-32768}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --enable-prefix-caching \
  --async-scheduling \
  --quantization modelopt_fp4 \
  --mamba-backend flashinfer \
  --moe-backend humming \
  --linear-backend humming \
  --mamba-cache-mode align \
  --mamba-ssu-algorithm simple \
  --mamba-ssm-cache-dtype float16 \
  --reasoning-parser nemotron_v3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice
