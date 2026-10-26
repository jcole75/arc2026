#!/usr/bin/env bash
# dots3-note-prev (keep-K int4 compressed-tensors) on 4x L4 with PP=4, vLLM 0.30.0 + dots3_sm89 plugin.
#
#   MODEL=/path/to/dots3-keep96-int4 bash serve_l4_pp4.sh
#
# Install the plugin once into the serving venv:  pip install /path/to/plugin_sm89
# (entry point vllm.general_plugins -> dots3_sm89:register; it loads in the engine core and all 4 PP workers).
set -euo pipefail
MODEL=${MODEL:?set MODEL to the dots3 HF dir}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-65536}
MAX_SEQS=${MAX_SEQS:-24}
BATCHED=${BATCHED:-4096}

# DSA layers sit at 0,1,5,9,13,...,45 (13 of 46).  The default even split (12/12/11/11) gives
# rank 0 four DSA layers + embeddings.  10,12,12,12 -> DSA 3/3/3/4 and lighter rank 0.
export VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-10,12,12,12}
export VLLM_USE_DEEP_GEMM=0                 # sm89: FP8-block dense GEMMs use Marlin/Triton anyway; be explicit
# Humming's FP8 kernel asserts on dots3's shared-expert block-scale shape ((12,40) vs (13,40), seen on the
# 3090 proxy run); skip it so the Marlin FP8 kernel is picked for the FP8-block dense layers.
export VLLM_DISABLED_KERNELS=${VLLM_DISABLED_KERNELS:-HummingFP8ScaledMMLinearKernel}
export CUDA_CACHE_MAXSIZE=4294967296        # FA2 wheel ships sm_80 SASS; sm_89 needs no JIT but keep the cache large
export DOTS3_SM89_PATCH=auto                # plugin activates on compute capability 8.x only
# optional tuning (defaults chosen on the 3090 bench; see bench/bench_kernels.py):
#   DOTS3_SM89_BLOCK_H=32 DOTS3_SM89_BLOCK_N=32 DOTS3_SM89_ROW_SPLIT_BUDGET=256 DOTS3_SM89_DECODE_THRESHOLD=256

exec vllm serve "$MODEL" \
  --port "$PORT" \
  --pipeline-parallel-size 4 --tensor-parallel-size 1 \
  --kv-cache-dtype auto --block-size 64 \
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$BATCHED" \
  --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
  --trust-remote-code \
  "$@"
# Fallbacks if the top-k kernel misbehaves on sm89:
#   --kernel-config '{"sparse_indexer_topk_backend": "flashinfer"}'   (needs flashinfer-python)
#   --kernel-config '{"sparse_indexer_topk_backend": "torch"}'        (slow reference)
