#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-vllm/vllm-openai:v0.27.1}"
MODEL_HOST_PATH="${MODEL_HOST_PATH:-/lambda/nfs/east-3/arc2026-drm/overnight_20260823/models/Qwen3.6-35B-A3B-FP8}"
MODEL_CONTAINER_PATH="/models/Qwen3.6-35B-A3B-FP8"
CONTAINER_NAME="${CONTAINER_NAME:-qwen36-35b-a3b-fp8-vllm}"
PORT="${PORT:-8000}"

if [[ ! -s "$MODEL_HOST_PATH/config.json" ]]; then
  echo "Missing model config: $MODEL_HOST_PATH/config.json" >&2
  exit 2
fi
if [[ ! -s "$MODEL_HOST_PATH/model.safetensors.index.json" ]]; then
  echo "Missing model index: $MODEL_HOST_PATH/model.safetensors.index.json" >&2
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
  --served-model-name qwen36-35b-a3b-arc \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len "${MAX_MODEL_LEN:-131072}" \
  --max-num-seqs "${MAX_NUM_SEQS:-8}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-32768}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --enable-prefix-caching \
  --async-scheduling \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --language-model-only
