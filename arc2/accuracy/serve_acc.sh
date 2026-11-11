#!/bin/bash
# Author: Claude Opus 5.5 (autoresearch-arena session), 12-October-2026.
# PURPOSE: Start the vLLM server the ARC-2 accuracy checks use on Jethro (DGX Spark GB10), one
#   setting at a time: which 27B checkpoint, which KV cache format, which attention backend.
#   Container opus-arc2-acc on loopback port 8013, separate from Bubba's bubba-arc2-qwen27b (8011).
#   Image and base flags follow ~/arc2/bubba-20261007/code/serve_27b.sh (Son's aarch64 vLLM build).
#   Env: WEIGHTS=nvfp4|fp8|int4|w8a8 (unsloth NVFP4 / official FP8 that Kaggle serves / RedHat INT4 W4A16 /
#        RukaRat INT8 W8A8 imatrix, Son's "wawa" ask of 12-Oct) | w4gptq (josephayanda GPTQ W4A16, the
#        4-bit weights attached on Kaggle, copied from the Mac because the Kaggle login stays off Jethro),
#        KV_DTYPE (fp8, auto, int4_per_token_head, int8_per_token_head, turboquant_k8v4, ...),
#        ATTN (default TRITON_ATTN, the backend the Kaggle notebook forces; auto = vLLM picks),
#        MTPK (0 = no drafter; a non-auto ATTN is pinned for the drafter as well),
#        SEQS, GPU_UTIL (0.70 leaves room for Son's CASMI trainer), BATCHED, EAGER=1 (skip compile
#        and graphs: prefill scoring does not need them), CTX, DISABLED_KERNELS (passed to vLLM as
#        VLLM_DISABLED_KERNELS: GB10 is sm_121, where CUTLASS has no INT8, so the W8A8 check runs
#        CutlassInt8ScaledMMLinearKernel's Triton sibling, the same integer math).
#   Stop: docker stop opus-arc2-acc && docker rm opus-arc2-acc
# SRP/DRY check: Pass - serve flags only; scoring and generation are drift_probe.py and gen_traces.py.
set -euo pipefail
PORT=8013
NAME=opus-arc2-acc
if ss -ltn | grep -q ":${PORT} "; then echo "ABORT: port ${PORT} in use" >&2; exit 1; fi
docker rm "$NAME" >/dev/null 2>&1 || true
case "${WEIGHTS:-nvfp4}" in
  nvfp4) REPO=models--unsloth--Qwen3.8-27B-NVFP4 ;;
  fp8)   REPO=models--Qwen--Qwen3.8-27B-FP8 ;;
  int4)  REPO=models--RedHatAI--Qwen3.8-27B-INT4 ;;
  w8a8)  REPO=models--RukaRat--Qwen3.8-27B-INT8-W8A8-imatrix-MTP ;;
  w4gptq) REPO=models--josephayanda--qwen3-8-27b-gptq-w4a16 ;;
  *) echo "ABORT: WEIGHTS must be nvfp4, fp8, int4, w8a8 or w4gptq" >&2; exit 1 ;;
esac
MODEL_DIR=$(ls -d $HOME/.cache/huggingface/hub/$REPO/snapshots/* | head -1)
SNAP=${MODEL_DIR#$HOME/.cache/huggingface/}
ARGS=(--served-model-name qwen3.8-27b --port 8000 --max-model-len "${CTX:-131072}"
      --max-num-seqs "${SEQS:-16}" --gpu-memory-utilization "${GPU_UTIL:-0.70}" --seed 0
      --limit-mm-per-prompt '{"image":0,"video":0}' --kv-cache-dtype "${KV_DTYPE:-fp8}"
      --max-num-batched-tokens "${BATCHED:-8192}")
if [ "${ATTN:-TRITON_ATTN}" != "auto" ]; then ARGS+=(--attention-backend "${ATTN:-TRITON_ATTN}"); fi
if [ "${MTPK:-0}" != "0" ]; then
  # A non-default attention backend is pinned for the drafter too (it would otherwise pick its own).
  DRAFT_ATTN=""; if [ "${ATTN:-TRITON_ATTN}" != "auto" ]; then DRAFT_ATTN=',"attention_backend":"'"${ATTN:-TRITON_ATTN}"'"'; fi
  ARGS+=(--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":'"$MTPK$DRAFT_ATTN"'}')
fi
if [ "${EAGER:-0}" = "1" ]; then ARGS+=(--enforce-eager); fi
if [ "${PREFIX:-0}" = "1" ]; then ARGS+=(--enable-prefix-caching); else ARGS+=(--no-enable-prefix-caching); fi
ENVS=()
if [ -n "${DISABLED_KERNELS:-}" ]; then ENVS+=(-e "VLLM_DISABLED_KERNELS=$DISABLED_KERNELS"); fi
docker run -d --name "$NAME" --gpus all --ipc=host "${ENVS[@]}" \
  -v $HOME/.cache/huggingface:/hfc:ro -p 127.0.0.1:${PORT}:8000 \
  --entrypoint vllm vllm/vllm-openai:qwen38-flash-next-pinned \
  serve /hfc/$SNAP "${ARGS[@]}"
echo "container $NAME started (weights ${WEIGHTS:-nvfp4}, kv ${KV_DTYPE:-fp8}, attn ${ATTN:-TRITON_ATTN}, mtp ${MTPK:-0}); logs: docker logs $NAME"
