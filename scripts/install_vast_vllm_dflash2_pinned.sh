#!/usr/bin/env bash
set -euo pipefail

# First vLLM revision containing the merged DFlash2 decoder-layer load fix.
VLLM_COMMIT=a9a17e7095a66ef6c6685a1c7ddd657781a78d3c
DFLASH_VENV=${DFLASH_VENV:-/workspace/vllm-dflash2-a9a17e709}

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required; refusing an unpinned installation fallback" >&2
  exit 2
fi

if [[ ! -x "$DFLASH_VENV/bin/python" ]]; then
  uv venv --python python3 "$DFLASH_VENV"
fi

VLLM_USE_PRECOMPILED=1 uv pip install --python "$DFLASH_VENV/bin/python" --upgrade \
  "vllm @ git+https://github.com/vllm-project/vllm.git@${VLLM_COMMIT}"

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
    raise SystemExit(f"expected vLLM commit {expected[:9]} in version, got {version}")
source = inspect.getsource(DFlashQwen3Model)
if (
    DFlashQwen3Model.decoder_layer_cls is not DFlashQwen3DecoderLayer
    or "self.decoder_layer_cls(" not in source
):
    raise SystemExit("DFlash2 decoder-layer indirection is absent")
print(f"verified vLLM {version} with DFlash2 loader fix")
PY
