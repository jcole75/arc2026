#!/bin/bash
# fp8 KV-cache accuracy arm on the GH200 (10-10 Kaggle sweep: every public 27B-on-L4 stack runs --kv-cache-dtype fp8 with
# TRITON_ATTN, drafter pinned via VLLM_FORCE_ATTN_BACKEND; halves KV bytes, so ~32 deep streams fit the Kaggle pool).
# Kaggle build (0.30 + patches, no window), MTP-2, fp32 SSM state, c16, eval120 attempt 1, uncapped xhigh. Compared with
# arm (d) (Triton, bf16 KV) and arm (e). Waits for the verify-followup replays; preemptible by an ARC-3 claim.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
NAME=direct_xhigh_a1_eval120_vllm030_triton_fp8kv_gh200_20261011; OUT=$A/runs/$NAME; mkdir -p $OUT
claimed() { grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; }
until grep -q "FINISH verify-followup replays\|FAIL verify-followup" $SCHED; do sleep 120; done
sleep 60; claimed && exit 0
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (fp8 KV accuracy arm, ~5 h, preemptible; container memhole)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
  -e ARC_RSWA_PREFIX_CAP=16384 -e VLLM_FORCE_ATTN_BACKEND=TRITON_ATTN -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 \
  -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $NV --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --attention-backend TRITON_ATTN --kv-cache-dtype fp8 --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
    sudo -n docker logs memhole > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
sudo -n docker logs memhole 2>&1 | grep -o "GPU KV cache size: [0-9,]* tokens" | head -1 > $OUT/kv_pool.txt
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
  --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds 30000 --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  if claimed; then kill $CP; echo "stopped for ARC-3 claim at $(TZ=America/Chicago date +%H:%M)" >> $OUT/direct.log; break; fi
  sleep 30
done
wait $CP 2>/dev/null
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
