#!/bin/bash
# Self-verification follow-up variants (user 10-10: next plans), replayed on the chain3 eval120 conversations on the
# Kaggle build (0.30 default backend, full attention, 16 streams, 32k cap). Three variants: verify, verify_alt, and the
# current second guess ("alt") at 32k (was 16k: 28 cap-outs). Waits for ARC-3's self-play reservation to finish.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
TR=$A/runs/direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/traces
claimed() { grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; }
# wait for the ARC-3 self-play FINISH line (expected ~07:30 CT 10-11), or no GPU process for 10 min after 08:00 CT
until grep -q "ARC-3: FINISH.*selfplay-pool-r2-20261010\|ARC-3: FINISH pool self-play" $SCHED; do
  if [ $(date +%s) -ge $(TZ=America/Chicago date -d "2026-10-11 08:00" +%s) ] && ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then sleep 600; nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]" || break; fi
  sleep 120
done
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START verify-followup replays (3 variants x ~1.3 h; container memhole; preemptible)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
  -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $NV --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
T0=$(date +%s); ok=1; until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then ok=0; break; fi; done
if [ $ok = 1 ]; then
  for v in verify verify_alt alt; do
    claimed && break
    O=$A/runs/followup_${v}_32k_chain3_eval120_vllm030_gh200_20261011; mkdir -p $O
    DIRECT_ARM_DIR=$D python3 $D/replay_second_guess.py $TR $O --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
      --max-tokens 32768 --concurrency 16 --prompt $v --seed 3000 > $O/run.log 2>&1
    echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH followup variant $v" >> $SCHED
  done
else echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL verify-followup replays (serve)" >> $SCHED; fi
sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH verify-followup replays" >> $SCHED
