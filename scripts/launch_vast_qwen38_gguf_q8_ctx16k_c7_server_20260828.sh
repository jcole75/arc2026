#!/usr/bin/env bash
set -euo pipefail

root=/workspace
runtime="$root/runtime"
model="$root/model/Qwen3.8-27B-UD-Q4_K_XL.gguf"
log="$root/eval_out/vast_qwen38_gguf_q8_ctx16k_c7_server_20260828.log"
pid_file="$root/eval_out/vast_qwen38_gguf_q8_ctx16k_c7_server_20260828.pid"

test -x "$runtime/llama-server"
test -s "$model"
mkdir -p "$root/eval_out"

export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=0

nohup "$runtime/llama-server" \
  --model "$model" \
  --host 127.0.0.1 \
  --port 8085 \
  --alias qwen3.8-27b-ud-q4-k-xl \
  --ctx-size 114688 \
  --n-gpu-layers 999 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --batch-size 2048 \
  --ubatch-size 512 \
  --threads 8 \
  --parallel 7 \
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
  --reasoning-effort medium \
  --reasoning-budget 8192 \
  --no-reasoning-preserve \
  >"$log" 2>&1 &

pid=$!
printf '%s\n' "$pid" >"$pid_file"
printf 'launched pid=%s log=%s\n' "$pid" "$log"

