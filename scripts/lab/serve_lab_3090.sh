#!/bin/bash
# Single-stream 27B server on the RTX 3090 for the single-item lab notebook (port 18090, model "q27").
#   serve_lab_3090.sh [full] [max_model_len] [kv_bytes]   full attention (W4A16-AutoRound + int8 lm_head, fp8 KV, MTP-2).
#                                                         3090 ceiling ~140k tokens next to these weights.
#   serve_lab_3090.sh rswa<W>                             rolling reasoning window: the 16 attention layers see the whole
#                                                         prompt + the last W generated tokens (R-SWA, patched vLLM);
#                                                         memory is bounded, so context is Kaggle's 262,144.
#                                                         Variants: scripts/lab/make_rswa_variant.py W (4096 and 8192 exist).
# Logs: /media/jcole75/8T/arc2026-runs/speed3090_20261004/lab_single/server.log
set -u
MODE=${1:-full}
case $MODE in [0-9]*) set -- full "$@"; MODE=full ;; esac
cd /home/jcole75/arc2026
export ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1
M=/home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8
COMMON=(--quantization compressed-tensors --max-num-batched-tokens 1024 --no-enable-prefix-caching
        --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --mamba-ssm-cache-dtype float16 --max-num-seqs 1)
if [ "$MODE" = full ]; then
  LEN=${2:-140000}; KV=${3:-5261334937}   # ~5.25 GiB free after weights when other processes hold ~1.5 GB
  exec scripts/speed3090/serve.sh lab_single $M "${COMMON[@]}" --max-model-len $LEN --kv-cache-dtype fp8 \
    --attention-backend FLASHINFER --kv-cache-memory-bytes $KV
fi
W=${MODE#rswa}
[ -d $M-rswa$W ] || /home/jcole75/arc2026/.venv/bin/python scripts/lab/make_rswa_variant.py $W
export ARC_PTH_ALIGN16=1 ARC_RSWA_PREFIX_CAP=16384
exec scripts/speed3090/serve.sh lab_single $M-rswa$W "${COMMON[@]}" --max-model-len 262144 \
  --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN --kv-cache-memory-bytes ${2:-5261334937}
