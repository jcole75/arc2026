#!/usr/bin/env bash
# Author: Claude Opus 5.5 (Bubba sub-agent, arc-expert-usage)
# Date: 28-September-2026
# PURPOSE: Measurement-only variant of serve_flashnext.sh. Serves Son's prune384 Flash-Next with a
#   patched model file that counts, per layer, which experts the router picks (served 384 and the
#   original full 512 router on the same hidden states). Eager mode so the hook runs, no MTP, small KV.
#   Usage: serve_eu.sh start | stop | logs
# SRP/DRY check: Pass - copies serve_flashnext.sh flags; only adds the hook mount, /stats, eager, mm limit.
set -euo pipefail
BASE=/home/son/flashnext-local
EU=/dev/shm/bubba_eu
NAME=arc3-flashnext-eu
IMAGE=vllm/vllm-openai:qwen38-flash-next-pinned
SITE=/usr/local/lib/python3.12/dist-packages/vllm
case "${1:-}" in
start)
  docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && { echo "exists; stop first" >&2; exit 1; }
  mkdir -p "$EU/stats"; chmod 777 "$EU/stats"
  docker run -d --name "$NAME" --gpus all --network host --ipc host \
    --cap-add SYS_PTRACE --security-opt label=disable --ulimit memlock=-1 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_USE_DEEP_GEMM=0 \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800 \
    -e OMP_NUM_THREADS=4 -e ARC3_PLE_MMAP_PATH=/ple/ple-table.fp8 \
    -v "$BASE/model:/model:ro" -v "$BASE/ple:/ple:ro" -v "$EU:/eu:ro" -v "$EU/stats:/stats" \
    -v "$BASE/patch/ple_layer.py:$SITE/models/qwen3_8_flash_next/nvidia/ple_layer.py:ro" \
    -v "$EU/model_eu.py:$SITE/models/qwen3_8_flash_next/nvidia/model.py:ro" \
    "$IMAGE" /model \
      --served-model-name qwen3.8-flash-next --host 127.0.0.1 --port 1235 \
      --max-model-len 102400 --max-num-seqs 2 --kv-cache-memory-bytes 5G \
      --max-num-batched-tokens 8192 --no-enable-prefix-caching --seed 0 \
      --distributed-executor-backend mp --enforce-eager \
      --limit-mm-per-prompt '{"image":64}' \
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  echo started ;;
stop) docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm "$NAME" >/dev/null 2>&1 || true; echo stopped; free -g | head -2 ;;
logs) docker logs --tail "${TAIL:-40}" "$NAME" 2>&1 ;;
*) echo "usage: $0 start|stop|logs" >&2; exit 2 ;;
esac
