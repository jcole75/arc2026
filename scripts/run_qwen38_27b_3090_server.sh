#!/usr/bin/env bash
# Serve Unsloth Qwen3.8-27B UD-Q4_K_XL on a single RTX 3090 (24 GB).
#
# Why this quant: 4-bit Unsloth Dynamic V3.0 (~17.9 GB) is the 24 GB sweet
# spot. Q5/Q6 leave too little room for MTP + KV; NVFP4 is Blackwell-only.
# MTP speculative decode is the main 3090 speed win (~1.4-2x).
set -euo pipefail

ROOT="${QWEN38_ROOT:-/media/jcole75/8T/arc2026-models/qwen38}"
MODEL="${QWEN38_MODEL:-$ROOT/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
LLAMA_BIN="${QWEN38_LLAMA_BIN:-/home/jcole75/llama.cpp-qwen38/build/bin/llama-server}"
HOST="${QWEN38_HOST:-127.0.0.1}"
PORT="${QWEN38_PORT:-8085}"
CTX="${QWEN38_CTX:-49152}"
THREADS="${QWEN38_THREADS:-8}"
LOG="${QWEN38_LOG:-$ROOT/llama-server-3090.log}"

if [[ ! -f "$MODEL" ]]; then
  echo "Missing model: $MODEL" >&2
  exit 1
fi
if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "Missing llama-server: $LLAMA_BIN" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"

exec "$LLAMA_BIN" \
  --model "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --alias "qwen3.8-27b-ud-q4-k-xl" \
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
  --spec-type draft-mtp \
  --spec-draft-n-max 2 \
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
  --reasoning-effort "${QWEN38_REASONING_EFFORT:-xhigh}" \
  --reasoning-budget "${QWEN38_REASONING_BUDGET:-16384}" \
  --no-reasoning-preserve \
  --log-file "$LOG"
