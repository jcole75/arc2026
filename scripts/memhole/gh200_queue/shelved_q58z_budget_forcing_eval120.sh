#!/bin/bash
# Budget forcing A/B (10-20): the forum's 60-66% teams run the 27B over every task with ONE pass and a forced commit after
# ~49k reasoning tokens (NguyenThanhNhan, mikelou1). Our q58 records: 31-36% of first turns end at the 64k cap with no
# grid, holding ~50% of all completion tokens. Arms, 60 min each from a fresh server at the entry config (n16, cap 65536,
# chain-tests, no follow-up): CTRL (no budget), B49 (--thinking-budget 49152), B40 (--thinking-budget 40960).
# vLLM 0.30 honors the per-request thinking_token_budget (chat_completion/protocol.py); direct_arm sends it. Preemptible.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
CL=$M/budget_20261020/direct_arm.py; NAME=budget_forcing_eval120_gh200_20261020; ROOT=$A/runs/$NAME; mkdir -p $ROOT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (3 arms x 60 min + loads, ~3.6 h; preemptible; container memhole-budget port 18094)" >> $SCHED
for ARM in CTRL B49 B40; do
  claimed && break
  OUT=$ROOT/$ARM; mkdir -p $OUT
  case $ARM in CTRL) X="";; B49) X="--thinking-budget 49152";; B40) X="--thinking-budget 40960";; esac
  sudo -n docker rm -f memhole-budget >/dev/null 2>&1
  sudo -n docker run -d --name memhole-budget --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18094 --max-model-len 262144 \
    --kv-cache-memory-bytes 47244640256 --max-num-batched-tokens 8192 --max-num-seqs 16 --reasoning-parser qwen3 \
    --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float32 \
    --kv-offloading-size 32 --kv-offloading-backend native \
    --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > $OUT/docker_run.out
  T0=$(date +%s); until curl -sf http://127.0.0.1:18094/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole-budget | grep -q .; then
      sudo -n docker logs memhole-budget > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole-budget; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME $ARM (serve)" >> $SCHED; exit 1; fi; done
  curl -s http://127.0.0.1:18094/metrics > $OUT/metrics_start.txt
  python3 $CL --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18094 --model qwen38-nvfp4 \
    --effort xhigh --max-tokens 65536 --attempts 1 --concurrency 16 --chain-tests --context-tokens 262144 --seed-base 20261020 \
    --template $D/arcprize_system_prompt.txt --deadline-seconds 3600 --save-traces $X > $OUT/direct.log 2>&1 & CP=$!
  S0=$(date +%s)
  while kill -0 $CP 2>/dev/null; do
    claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }
    [ $(( $(date +%s) - S0 )) -ge 3900 ] && { kill $CP; echo "window end" >> $OUT/direct.log; break; }
    sleep 30
  done
  wait $CP 2>/dev/null; curl -s http://127.0.0.1:18094/metrics > $OUT/metrics_end.txt
  sudo -n docker rm -f memhole-budget >/dev/null 2>&1
done
echo ok > $ROOT/DONE
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
