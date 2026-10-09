#!/bin/bash
# W32k/K0 memory-hole arm (user 10-09: did we try 32k? 3090 tried only W32k/K8k; GH200 W24k-visible 1.43x, W40k 0.98).
# Same server/client as arm (a) (0.30 + patches, TRITON_ATTN, MTP-2, bf16 KV, c16, eval120 attempt 1, uncapped xhigh).
# Starts after ARC-3's 18:15 GH200 run finishes (or at 20:30 CT if it never starts); stops on an ARC-3 CLAIMS GPU line.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; V=$A/models/memhole
NAME=direct_xhigh_a1_eval120_memhole_w32k_k0_gh200_20261009; OUT=$A/runs/$NAME; mkdir -p $OUT
STOP=$(( $(date +%s) + 86400 ))  # no fixed stop overnight; ARC-3 claim still stops it
# let ARC-3's reserved run go first: wait for its container to appear and finish (or 20:30 CT with no ARC-3 activity)
DEADLINE=$(TZ=America/Chicago date -d "today 20:30" +%s); SEEN=0
while true; do
  if sudo -n docker ps --format '{{.Names}}' | grep -q '^arc3'; then SEEN=1
  elif [ $SEEN = 1 ]; then break
  elif [ $(date +%s) -ge $DEADLINE ]; then break; fi
  sleep 60
done
sleep 120
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (memory-hole W32k/K0; overnight, preemptible by an ARC-3 claim; container memhole)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
  -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $V/nvfp4-rswa32768 --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --attention-backend TRITON_ATTN --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
    sudo -n docker logs memhole > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
( while sleep 60; do echo "$(date +%s) $(curl -s http://127.0.0.1:18081/metrics | grep -E '^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting)' | awk '{printf "%s=%s ", $1, $2}')"; done ) > $OUT/kv_metrics.log 2>&1 & SP=$!
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
  --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds 30000 --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  if [ $(date +%s) -ge $STOP ] || grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then kill $CP; echo "stopped early at $(TZ=America/Chicago date +%H:%M)" >> $OUT/direct.log; break; fi
  sleep 30
done
wait $CP 2>/dev/null; kill $SP
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
