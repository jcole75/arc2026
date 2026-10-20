#!/usr/bin/env bash
# Author: Claude Opus 5.5 (Bubba sub-agent, two-spark-full-flashnext-expert-count)
# Date: 28-September-2026
# PURPOSE: Serve the FULL unpruned Flash-Next (512 experts, rebuilt by rebuild_full.py into
#   ~/flashnext-local/model-full) on ONE Spark (Jethro), n-gram table mapped from disk, same image and
#   mandatory flags as serve_flashnext.sh (mp executor, SYS_PTRACE). Two modes:
#     MODE=serve (default)  normal server with CUDA graphs, optional MTP draft tokens - for the speed gate.
#     MODE=eu               measurement server: patched model file (make_patch_full.py) mounted, eager,
#                           no MTP, stats written to $EU/stats. Port 1235.
#   Usage: serve_full.sh start | stop | status | logs      Knobs: KV_BYTES=4G SEQS=4 CTX=102400 MTP=0 OMP=4
# SRP/DRY check: Pass - lifecycle only; flags copied from serve_flashnext.sh / serve_eu.sh.
set -euo pipefail
BASE=/home/son/flashnext-local
MODE=${MODE:-serve}
NAME=arc3-flashnext-full
IMAGE=vllm/vllm-openai:qwen38-flash-next-pinned
SITE=/usr/local/lib/python3.12/dist-packages/vllm
EU=${EU:-/dev/shm/bubba_eu_full}
KV_BYTES=${KV_BYTES:-4G}
SEQS=${SEQS:-4}
CTX=${CTX:-102400}
MTP=${MTP:-0}
OMP=${OMP:-4}
# vLLM refuses to start unless free unified memory >= util x total; page cache from the rebuild counts
# as used, so the default 0.92 fails. KV size is fixed by KV_BYTES, so this is only the startup check.
GPU_UTIL=${GPU_UTIL:-0.78}
case "${1:-}" in
start)
  docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && { echo "exists; stop first" >&2; exit 1; }
  test -f "$BASE/model-full/REBUILD_COMPLETE" || { echo "full model not rebuilt" >&2; exit 1; }
  test -f "$BASE/ple/ple-table.fp8.done" || { echo "PLE table not built" >&2; exit 1; }
  free -g | head -2
  EXTRA_V=(); EXTRA_A=(); PORT=1234
  if [ "$MODE" = eu ]; then
    PORT=1235
    mkdir -p "$EU/stats"; chmod 777 "$EU/stats"
    EXTRA_V=(-v "$EU/model_eu_full.py:$SITE/models/qwen3_8_flash_next/nvidia/model.py:ro" -v "$EU/stats:/stats"
             -e ARC3_EU_SUB="${SUB:-8}")
    EXTRA_A=(--enforce-eager --limit-mm-per-prompt '{"image":64}')
    SEQS=2
  elif [ "$MTP" -gt 0 ]; then
    EXTRA_A=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")
  fi
  docker run -d --name "$NAME" --gpus all --network host --ipc host \
    --cap-add SYS_PTRACE --security-opt label=disable --ulimit memlock=-1 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_USE_DEEP_GEMM=0 \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800 \
    -e OMP_NUM_THREADS="$OMP" -e ARC3_PLE_MMAP_PATH=/ple/ple-table.fp8 \
    -v "$BASE/model-full:/model:ro" -v "$BASE/ple:/ple:ro" \
    -v "$BASE/patch/ple_layer.py:$SITE/models/qwen3_8_flash_next/nvidia/ple_layer.py:ro" \
    "${EXTRA_V[@]}" \
    "$IMAGE" /model \
      --served-model-name qwen3.8-flash-next --host 127.0.0.1 --port "$PORT" \
      --max-model-len "$CTX" --max-num-seqs "$SEQS" --kv-cache-memory-bytes "$KV_BYTES" --gpu-memory-utilization "$GPU_UTIL" \
      --max-num-batched-tokens 8192 --no-enable-prefix-caching --seed 0 \
      --distributed-executor-backend mp \
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
      "${EXTRA_A[@]}"
  echo "started $NAME mode=$MODE port=$PORT kv=$KV_BYTES seqs=$SEQS mtp=$MTP" ;;
stop) docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm "$NAME" >/dev/null 2>&1 || true; echo "stopped $NAME"; free -g | head -2 ;;
status) docker ps -a --filter "name=^${NAME}$" --format '{{.Names}} {{.Status}}'; free -g | head -2 ;;
logs) docker logs --tail "${TAIL:-40}" "$NAME" 2>&1 ;;
*) echo "usage: $0 start|stop|status|logs" >&2; exit 2 ;;
esac
