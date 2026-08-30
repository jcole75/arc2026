#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/workspace/hf-cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=1800

exec vllm serve Qwen/Qwen3.8-27B-FP8 \
  --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name qwen38-27b-fp8 \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --max-num-seqs 12 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
