#!/bin/bash
# Exact Kaggle 27B config (n24, fp8 KV + Triton with drafter pinned, prefix caching, chain, 100k cap, xhigh) on eval120,
# new seed. Gives the token distribution and solves of the config we actually ship, for the 27B-only coverage sim
# (arm (e) was bf16 KV / 16 streams), and a second draw for noise. ~6 h; preemptible.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
NAME=direct_xhigh_a1_chain_eval120_kaggle_n24fp8_seed2_gh200_20261013; OUT=$A/runs/$NAME; mkdir -p $OUT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
# ARC-3 has the GPU ~01:30-05:45 CT 10-13 (scoped-memory screen); give it the window, then wait for the lock.
# 05:45 gate removed 22:50 CT: ARC-3 withdrew its window.
until ! sudo -n docker ps -q -f name=arc3-27b-vllm | grep -q . && ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; do sleep 120; done
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~6 h, preemptible; container memhole)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
  -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18081 --max-model-len 262144 \
  --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 8192 --max-num-seqs 24 --reasoning-parser qwen3 \
  --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"attention_backend\":\"TRITON_ATTN\"}'" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
    sudo -n docker logs memhole > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
  --effort xhigh --max-tokens 102400 --attempts 1 --concurrency 24 --chain-tests --seed-base 20261013 \
  --template $D/arcprize_system_prompt.txt --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }; sleep 30; done
wait $CP 2>/dev/null; curl -s http://127.0.0.1:18081/metrics > $OUT/metrics_end.txt
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
