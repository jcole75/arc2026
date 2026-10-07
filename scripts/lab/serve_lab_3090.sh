#!/bin/bash
# Single-stream 27B server on the RTX 3090 for the single-item lab notebook: one request at a time, as much context as
# the card allows (W4A16-AutoRound + int8 lm_head, fp8 KV, MTP-2, embeddings in host RAM, port 18090, model "q27").
# usage: serve_lab_3090.sh [max_model_len] [kv_cache_bytes]     logs: /media/jcole75/8T/arc2026-runs/speed3090_20261004/lab_single/
set -u
LEN=${1:-140000}; KV=${2:-5261334937}   # 3090: ~5.25 GiB is free after weights when other processes hold ~1.5 GB; 4.9 GiB KV leaves margin; ~143k tokens fp8
cd /home/jcole75/arc2026
export ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1
exec scripts/speed3090/serve.sh lab_single /home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8 \
  --quantization compressed-tensors --max-num-batched-tokens 1024 --no-enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --mamba-ssm-cache-dtype float16 \
  --max-model-len $LEN --max-num-seqs 1 --kv-cache-dtype fp8 --attention-backend FLASHINFER --kv-cache-memory-bytes $KV
