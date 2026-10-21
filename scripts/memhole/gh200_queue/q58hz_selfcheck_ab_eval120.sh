#!/bin/bash
# Self-check follow-up A/B (10-21, user-approved): near-miss analysis shows 18-19% of eval120 outputs are same-shape answers
# with <=5% wrong cells on every stack. Arms, each a fresh 27B NVFP4 server at the entry config (n16, cap 65536, chain,
# follow-up), 100-min windows on eval120 smallest-first: CTRL = --second-guess (alternative interpretation), SELF =
# --second-guess --self-check (verify the rule on the largest training example, repair the test grid). Compare first-answer
# solves, follow-up conversions (grid != first and correct), follow-up tokens. Respects the ARC-3 window like q59.
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; free_polls=0
while true; do
  h=$(TZ=America/Chicago date +%H%M)
  if [ "$h" -lt 0800 ] || [ "$h" -ge 1605 ]; then break; fi
  last=$(grep "ARC-3:" $SCHED | tail -1)
  if echo "$last" | grep -q "GPU free for ARC-2" && ! echo "$last" | grep -q "CLAIMS GPU"; then free_polls=$((free_polls+1)); else free_polls=0; fi
  [ $free_polls -ge 5 ] && break
  sleep 120
done
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
CL=$M/selfcheck_20261021/direct_arm.py; NAME=selfcheck_ab_eval120_gh200_20261021; ROOT=$A/runs/$NAME; mkdir -p $ROOT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (2 arms x 100 min + loads, ~4 h; preemptible; container memhole-selfcheck port 18095)" >> $SCHED
for ARM in CTRL SELF; do
  claimed && break
  OUT=$ROOT/$ARM; mkdir -p $OUT
  case $ARM in CTRL) X="";; SELF) X="--self-check";; esac
  sudo -n docker rm -f memhole-selfcheck >/dev/null 2>&1
  sudo -n docker run -d --name memhole-selfcheck --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18095 --max-model-len 262144 \
    --kv-cache-memory-bytes 47244640256 --max-num-batched-tokens 8192 --max-num-seqs 16 --reasoning-parser qwen3 \
    --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float32 \
    --kv-offloading-size 32 --kv-offloading-backend native \
    --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > $OUT/docker_run.out
  T0=$(date +%s); until curl -sf http://127.0.0.1:18095/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole-selfcheck | grep -q .; then
      sudo -n docker logs memhole-selfcheck > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole-selfcheck; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME $ARM (serve)" >> $SCHED; exit 1; fi; done
  python3 $CL --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18095 --model qwen38-nvfp4 \
    --effort xhigh --max-tokens 65536 --attempts 1 --concurrency 16 --chain-tests --context-tokens 262144 --seed-base 20261021 \
    --template $D/arcprize_system_prompt.txt --deadline-seconds 6000 --second-guess --second-guess-max-tokens 16384 --save-traces $X > $OUT/direct.log 2>&1 & CP=$!
  S0=$(date +%s)
  while kill -0 $CP 2>/dev/null; do
    claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }
    [ $(( $(date +%s) - S0 )) -ge 6600 ] && { kill $CP; echo "window end" >> $OUT/direct.log; break; }
    sleep 30
  done
  wait $CP 2>/dev/null; curl -s http://127.0.0.1:18095/metrics > $OUT/metrics_end.txt
  sudo -n docker rm -f memhole-selfcheck >/dev/null 2>&1
done
echo ok > $ROOT/DONE
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
