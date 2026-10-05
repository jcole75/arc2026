#!/bin/bash
# Recommended 27B serving configs for the local RTX 3090 (3090 speed study, docs/experiments/speed3090_longctx_20261004.md).
# Needs the local vLLM 0.30 venv patched by scripts/speed3090/patch_vllm030.py and the variants built by make_variant.py.
#   serve_best.sh lossless   W4A16-AutoRound + int8 lm_head, fp8 KV (FlashInfer), full attention, MTP-2.
#                            2 x 48k: 107 tok/s; 3 x 44k: 146 tok/s (llama.cpp baseline 2 x 48k: 39 tok/s).
#   serve_best.sh rswa       same weights, R-SWA (prompt + last 4,096 generated tokens visible to the 16 attention
#                            layers), int8 per-token-head KV with 16-byte-aligned packing, Triton. 7 streams ~245 tok/s
#                            at any depth. Lossy: check its ARC accuracy before using it for submissions.
set -u
MODE=${1:-lossless}; M=/home/jcole75/models
cd /home/jcole75/arc2026
export ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1
COMMON=(--quantization compressed-tensors --max-num-batched-tokens 1024 --no-enable-prefix-caching
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --mamba-ssm-cache-dtype float16)
case $MODE in
  lossless)
    exec scripts/speed3090/serve.sh best_lossless $M/Qwen3.8-27B-W4A16-AR-lmh8 "${COMMON[@]}" \
      --max-model-len 131072 --max-num-seqs 8 --kv-cache-dtype fp8 --attention-backend FLASHINFER \
      --kv-cache-memory-bytes 5905580032 ;;
  rswa)
    export ARC_PTH_ALIGN16=1
    exec scripts/speed3090/serve.sh best_rswa $M/Qwen3.8-27B-W4A16-AR-lmh8-rswa4096 "${COMMON[@]}" \
      --max-model-len 131072 --max-num-seqs 7 --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN \
      --kv-cache-memory-bytes 5905580032 ;;
  *) echo "usage: serve_best.sh lossless|rswa"; exit 2 ;;
esac
