#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/workspace/hf-cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=1800

TARGET_REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
DRAFT_REVISION=dedf8df68adfb1afeaf7b7480c0a0243108177b4
VLLM_COMMIT=a9a17e7095a66ef6c6685a1c7ddd657781a78d3c
DFLASH_VENV=${DFLASH_VENV:-/workspace/vllm-dflash2-a9a17e709}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-16384}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-7}

[[ -x "$DFLASH_VENV/bin/python" && -x "$DFLASH_VENV/bin/vllm" ]]

"$DFLASH_VENV/bin/python" - "${VLLM_COMMIT}" <<'PY'
from __future__ import annotations

import importlib.metadata
import inspect
import sys

from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3Model,
)

expected = sys.argv[1]
version = importlib.metadata.version("vllm")
if expected[:9] not in version:
    raise SystemExit(f"refusing unpinned vLLM {version}; expected {expected[:9]}")
if (
    DFlashQwen3Model.decoder_layer_cls is not DFlashQwen3DecoderLayer
    or "self.decoder_layer_cls(" not in inspect.getsource(DFlashQwen3Model)
):
    raise SystemExit("refusing vLLM without the merged DFlash2 loader fix")
PY

# Fail closed if the full BF16 draft cannot initialize and retain this exact
# serving envelope. Do not add CPU offload, reduced context, or a pruned draft
# vocabulary as an automatic fallback.
exec "$DFLASH_VENV/bin/vllm" serve Qwen/Qwen3.8-27B-FP8 \
  --revision "${TARGET_REVISION}" \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name qwen38-27b-fp8 \
  --tensor-parallel-size 2 \
  --disable-custom-all-reduce \
  --no-enable-prefix-caching \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-cache-dtype auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --language-model-only \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"incoai/Qwen3.8-27B-DFlash2\",\"revision\":\"${DRAFT_REVISION}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}"
