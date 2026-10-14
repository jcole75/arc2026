#!/bin/bash
# Second unhinted 27B attempt (new seed, 100k cap = Kaggle cap) on the 245 NVARC v2 pool outputs the 10-12 first pass missed (137 of them hit the 65k cap). Yields on-policy correct traces on HARD puzzles = rejection-sampling (RFT) rows, the next fine-tune test if the C1f anchor control is clean.
# Purpose, useful whatever C1e shows: (a) the 27B's own correct traces = anchor/replay rows for any later fine-tune,
# (b) its failures = the puzzles to hint for scaling hint distillation. Kaggle build (vLLM 0.30, NVFP4, MTP-2, fp32
# SSM), xhigh, one attempt, 65,536 completion cap (same cap as the C1c hinted generation), c16, traces saved.
# Window: GH200 free after ARC-3 stopped at 02:50 CT; ARC-3's next block is 18:15 CT, so stop launching at 17:15 CT
# and kill at 17:55 CT.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
P=$A/data/nvarc_v2_rft_pool_v1_20261012
NAME=direct_xhigh_a2_nvarc_v2_pool_failures245_cap100k_gh200_20261012; OUT=$A/runs/$NAME; mkdir -p $OUT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
until ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; do sleep 60; done
claimed && exit 0
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
STOP_LAUNCH=$(TZ=America/Chicago date -d "today 17:15" +%s); HARD=$(TZ=America/Chicago date -d "today 17:55" +%s)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (second unhinted attempt, new seed, 100k cap, on the 245 pool outputs the first pass missed; ends by 17:55 CT before ARC-3's 18:15 block; preemptible; container memhole)" >> $SCHED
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
python3 $D/direct_arm.py --challenges $P/challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
  --effort xhigh --max-tokens 102400 --attempts 1 --seed-base 20261012 --targets $P/attempt2_targets.json --concurrency 16 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds $(( STOP_LAUNCH - $(date +%s) )) --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  if claimed; then kill $CP; echo "stopped for ARC-3 claim at $(TZ=America/Chicago date +%H:%M)" >> $OUT/direct.log; break; fi
  if [ $(date +%s) -ge $HARD ]; then kill $CP; echo "stopped at the 17:55 CT hard limit" >> $OUT/direct.log; break; fi
  sleep 30
done
wait $CP 2>/dev/null
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
