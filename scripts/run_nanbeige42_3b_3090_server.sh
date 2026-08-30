#!/usr/bin/env bash
# Serve Nanbeige4.2-3B Q8_0 with the model authors' llama.cpp branch.
set -euo pipefail

ROOT="${NANBEIGE42_ROOT:-/media/jcole75/8T/arc2026-models/nanbeige42}"
MODEL="${NANBEIGE42_MODEL:-$ROOT/gguf/Nanbeige_Nanbeige4.2-3B-Q8_0.gguf}"
LLAMA_BIN="${NANBEIGE42_LLAMA_BIN:-$ROOT/runtime/llama-server}"
CUDA_COMPAT="${NANBEIGE42_CUDA_COMPAT:-$ROOT/nvidia535-compat/usr/lib/x86_64-linux-gnu}"
HOST="${NANBEIGE42_HOST:-127.0.0.1}"
PORT="${NANBEIGE42_PORT:-8091}"
# 262K needs a ~23.4 GiB KV cache for this 44-effective-layer looped model.
# 160K leaves enough room for Q8 weights and CUDA compute buffers on a 24 GB 3090.
CTX="${NANBEIGE42_CTX:-163840}"
THREADS="${NANBEIGE42_THREADS:-8}"
REASONING_BUDGET="${NANBEIGE42_REASONING_BUDGET:--1}"
LOG="${NANBEIGE42_LOG:-$ROOT/llama-server-3090.log}"

if [[ ! -f "$MODEL" ]]; then
  echo "Missing model: $MODEL" >&2
  exit 1
fi
if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "Missing llama-server: $LLAMA_BIN" >&2
  exit 1
fi
if [[ ! -f "$CUDA_COMPAT/libcuda.so.535.309.01" ]]; then
  echo "Missing NVIDIA 535 compatibility library: $CUDA_COMPAT" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"
export LD_LIBRARY_PATH="$CUDA_COMPAT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$LLAMA_BIN" \
  --model "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --alias "nanbeige4.2-3b-q8_0" \
  --ctx-size "$CTX" \
  --n-gpu-layers 999 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --batch-size 2048 \
  --ubatch-size 512 \
  --threads "$THREADS" \
  --parallel 1 \
  --cont-batching \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --repeat-penalty 1.0 \
  --presence-penalty 0.0 \
  --offline \
  --jinja \
  --reasoning on \
  --reasoning-format deepseek \
  --reasoning-budget "$REASONING_BUDGET" \
  --reasoning-preserve \
  --chat-template-kwargs '{"preserve_thinking":true,"tool_call_format":"xml"}' \
  --timeout 7200 \
  --metrics \
  --log-file "$LOG"
