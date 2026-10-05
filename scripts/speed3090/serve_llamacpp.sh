#!/bin/bash
# Baseline: the prior local 3090 setup (scripts/run_qwen38_27b_3090_server.sh) — llama.cpp-qwen38 build, Unsloth
# UD-Q4_K_XL, q8_0 KV, flash attention, MTP-2 — with N parallel slots for the long-context concurrency study.
# usage: serve_llamacpp.sh <run_name> <parallel> <ctx_total> [extra llama-server args]
set -u
NAME=$1; PAR=$2; CTX=$3; shift 3
OUT=/media/jcole75/8T/arc2026-runs/speed3090_20261004/$NAME; mkdir -p $OUT
BIN=${LLAMA_BIN:-/home/jcole75/llama.cpp-qwen38/build/bin/llama-server}
MODEL=${QWEN38_MODEL:-/media/jcole75/8T/arc2026-models/qwen38/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf}
echo "$BIN $MODEL parallel=$PAR ctx=$CTX $*" > $OUT/cmd.txt
exec $BIN --model $MODEL --host 127.0.0.1 --port 18090 --alias q27 --ctx-size $CTX --n-gpu-layers 999 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 2048 --ubatch-size 512 --threads 8 \
  --parallel $PAR --cont-batching --spec-type draft-mtp --spec-draft-n-max 2 --temp 1.0 --top-p 0.95 --top-k 20 \
  --min-p 0.0 --offline --jinja --metrics "$@" --log-file $OUT/server.log > $OUT/stdout.log 2>&1
