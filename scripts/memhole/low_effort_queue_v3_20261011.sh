#!/bin/bash
# Direct low-effort eval120 arm (lab, 10-10): ARC Prize's per-task data has low solving 8 tasks xhigh missed (union 48
# vs 40 of 120) at a fraction of the tokens; our "low is useless" (1/50) was the agent harness. Kaggle build (0.30 default
# backend), MTP-2, fp32 SSM, c16, --effort low, one attempt, uncapped. Paired with arm (e) for the xhigh ∪ low union.
# v2 (22:30 CT): runs right after ARC-3's self-play reservation; the verify replays moved to the H100.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
NAME=direct_low_a1_eval120_vllm030_default_gh200_20261011; OUT=$A/runs/$NAME; mkdir -p $OUT
claimed() { grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; }
# v3 (09:05 CT): the GPU is free now (ARC-3 finished 02:56; v2 waited on a line that never came). Wait only for a free GPU.
until ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; do sleep 60; done
claimed && exit 0
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (direct low effort, ~1-2 h, preemptible; container memhole)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
  -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $NV --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
    sudo -n docker logs memhole > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
  --effort low --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds 14400 --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  if claimed; then kill $CP; echo "stopped for ARC-3 claim at $(TZ=America/Chicago date +%H:%M)" >> $OUT/direct.log; break; fi
  sleep 30
done
wait $CP 2>/dev/null
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
