#!/usr/bin/env bash
# Run the dots3 proxy e2e tests once the 3090 has enough free memory (the card
# is shared: a fine-tune (~6.6 GB) and a llama-server (~10 GB) were resident
# on 10-26, which leaves ~6 GB; the text-only int4 proxy needs ~14 GB + KV).
#   bash tests/run_e2e_when_free.sh [min_free_gb] [max_wait_minutes]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MIN_FREE=${1:-15}
MAX_WAIT=${2:-600}
PY=/home/jcole75/venv-vllm030/bin/python
LOG=$HERE/_e2e_when_free.log
waited=0
while :; do
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free_mb" -ge $((MIN_FREE * 1024)) ]; then break; fi
  if [ "$waited" -ge "$MAX_WAIT" ]; then echo "gave up after ${MAX_WAIT} min (free ${free_mb} MiB)" | tee "$LOG"; exit 2; fi
  sleep 60; waited=$((waited + 1))
done
echo "free ${free_mb} MiB after ${waited} min; running e2e" | tee "$LOG"
# gpu_memory_utilization is a fraction of the whole card; size it from what is free now.
util=$(python3 -c "print(min(0.9, round(($free_mb - 1024) / 24576, 2)))")
cd "$HERE/.." && DOTS3_PROXY_MIN_FREE_GB=$MIN_FREE DOTS3_PROXY_GPU_MEM_UTIL=$util DOTS3_PROXY_CPU_OFFLOAD_GB=0 \
  $PY -m pytest -q tests/test_e2e_proxy.py >> "$LOG" 2>&1
echo "exit=$?" >> "$LOG"
tail -3 "$LOG"
