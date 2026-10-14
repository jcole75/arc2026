#!/bin/bash
# Settings check for the low-effort line (user 10-13 22:00): does the bf16 27B also stop mid-think at low effort, or is
# the EOS-mid-think an NVFP4 quantization effect? Same dev40 slice, direct grid, --effort low, uncapped, repair-on-eos,
# bf16 weights, NO speculative decoding, NO quantization flag. Accuracy/finish-pattern test only. 1.25 h cap.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; BF=$A/models/Qwen3.8-27B-1d4bf0f2-20260829
NAME=direct_low_bf16_a1_dev40_gh200_20261013; OUT=$A/runs/$NAME; mkdir -p $OUT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
[ -f $BF/config.json ] || { echo "bf16 model missing" >> $OUT/direct.log; exit 1; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (bf16 27B, low effort, dev40, ~1.2 h, preemptible; container memhole)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
  -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  exec vllm serve $BF --served-model-name qwen38-bf16 --host 127.0.0.1 --port 18081 --max-model-len 262144 \
  --kv-cache-memory-bytes 30064771072 --max-num-batched-tokens 8192 --max-num-seqs 16 --reasoning-parser qwen3 \
  --enable-prefix-caching --language-model-only" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
    sudo -n docker logs memhole > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
HARD=$(( $(date +%s) + 4500 ))
python3 $D/direct_arm_repair.py --challenges $D/eval120_challenges.json --targets $D/dev40_targets_20261013.json --out $OUT \
  --base-url http://127.0.0.1:18081 --model qwen38-bf16 --effort low --max-tokens 102400 --attempts 1 --concurrency 16 \
  --chain-tests --repair-on-eos --seed-base 20261013 --template $D/arcprize_system_prompt.txt --deadline-seconds 3900 \
  --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }
  [ $(date +%s) -ge $HARD ] && { kill $CP; echo "stopped at the wall cap" >> $OUT/direct.log; break; }
  sleep 30; done
wait $CP 2>/dev/null; curl -s http://127.0.0.1:18081/metrics > $OUT/metrics_end.txt
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
