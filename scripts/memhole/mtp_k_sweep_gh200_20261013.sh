#!/bin/bash
# MTP draft-length sweep (10-13): vllm#52688 asks whether qwen3_5_mtp with num_speculative_tokens>1 reuses only MTP
# layer 0, which would make our MTP-2 second draft weak. Kaggle build (vLLM 0.30, NVFP4, fp32 SSM), 24 streams, eval120
# xhigh chain, 40 min per K in {1,2,3}; records generation tok/s and per-position acceptance from /metrics.
# Waits for a free GPU (after the null-LoRA resume), takes the lock, preemptible on an ARC-3 claim.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
NAME=mtp_k_sweep_n24_eval120_gh200_20261013; OUT=$A/runs/$NAME; mkdir -p $OUT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
sleep 120
until ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]" && ! sudo -n docker ps -q -f name=memhole | grep -q .; do sleep 60; done
claimed && exit 0
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (MTP K=1/2/3 throughput + acceptance, ~2.5 h, preemptible; container memhole)" >> $SCHED
for K in 1 2 3; do
  O=$OUT/k$K; mkdir -p $O; claimed && break
  sudo -n docker rm -f memhole >/dev/null 2>&1
  sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
    -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    exec vllm serve $NV --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 8192 --max-num-seqs 24 \
    --reasoning-parser qwen3 --quantization compressed-tensors --enable-prefix-caching \
    --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$K}'" > /dev/null
  T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
      sudo -n docker logs memhole > $O/server_fail.log 2>&1; continue 2; fi; done
  curl -s http://127.0.0.1:18081/metrics > $O/metrics_start.txt
  python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $O --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
    --effort xhigh --max-tokens 102400 --attempts 1 --concurrency 24 --chain-tests --template $D/arcprize_system_prompt.txt \
    --deadline-seconds 2400 > $O/direct.log 2>&1 & CP=$!
  T1=$(date +%s); while kill -0 $CP 2>/dev/null; do
    claimed && { kill $CP; break; }
    [ $(( $(date +%s) - T1 )) -ge 2460 ] && { curl -s http://127.0.0.1:18081/metrics > $O/metrics_end.txt; kill $CP; break; }
    [ $(( $(date +%s) - T1 )) -ge 600 ] && [ ! -f $O/metrics_10min.txt ] && curl -s http://127.0.0.1:18081/metrics > $O/metrics_10min.txt
    sleep 20; done
  [ -f $O/metrics_end.txt ] || curl -s http://127.0.0.1:18081/metrics > $O/metrics_end.txt
  wait $CP 2>/dev/null; sudo -n docker logs memhole > $O/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
done
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
