#!/bin/bash
# Adaptive admission vs static streams on an L4x4-sized KV pool (user idea 10-18). 27B NVFP4, vLLM 0.30, fp8 KV with
# 44 GiB (~1.26M tokens = the L4x4 pool), host tier 32 GB, prefix caching, MTP-2, cap 64k, chain + follow-up.
# Arms, 100 min each from a fresh server: S24 (Monday's entry), S32 static, AD32 (32 workers, floor 16, KV high 0.85).
# Measures generation/prompt tokens and preemptions from /metrics, outputs done, attempt-1 solves. Preemptible.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
ADM=$M/adm_20261019/direct_arm_adm.py; NAME=admission_l4pool_eval120_gh200_20261019; ROOT=$A/runs/$NAME; mkdir -p $ROOT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (3 arms x 100 min + restarts, ~5.5 h, ends before 08:00 CT; preemptible; container memhole-adm port 18091)" >> $SCHED
for ARM in S24 S32 AD32; do
  claimed && break
  OUT=$ROOT/$ARM; mkdir -p $OUT
  case $ARM in S24) CONC=24; X="";; S32) CONC=32; X="";; AD32) CONC=32; X="--admission-kv-high 0.85 --admission-floor 16 --admission-cooldown 90";; esac
  sudo -n docker rm -f memhole-adm >/dev/null 2>&1
  sudo -n docker run -d --name memhole-adm --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18091 --max-model-len 262144 \
    --kv-cache-memory-bytes 47244640256 --max-num-batched-tokens 8192 --max-num-seqs 32 --reasoning-parser qwen3 \
    --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float32 \
    --kv-offloading-size 32 --kv-offloading-backend native \
    --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > $OUT/docker_run.out
  T0=$(date +%s); until curl -sf http://127.0.0.1:18091/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole-adm | grep -q .; then
      sudo -n docker logs memhole-adm > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole-adm; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME $ARM (serve)" >> $SCHED; exit 1; fi; done
  sudo -n docker logs memhole-adm 2>&1 | grep "GPU KV cache size" > $OUT/kv_pool.txt
  curl -s http://127.0.0.1:18091/metrics > $OUT/metrics_start.txt
  python3 $ADM --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18091 --model qwen38-nvfp4 \
    --effort xhigh --max-tokens 65536 --attempts 1 --concurrency $CONC --chain-tests --second-guess --seed-base 20261019 \
    --template $D/arcprize_system_prompt.txt --deadline-seconds 6000 $X > $OUT/direct.log 2>&1 & CP=$!
  S0=$(date +%s)
  while kill -0 $CP 2>/dev/null; do
    claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }
    [ $(( $(date +%s) - S0 )) -ge 6000 ] && { curl -s http://127.0.0.1:18091/metrics > $OUT/metrics_end.txt; kill $CP; echo "window end" >> $OUT/direct.log; break; }
    [ $(( ($(date +%s) - S0) % 300 )) -lt 30 ] && curl -s http://127.0.0.1:18091/metrics | grep -E "^vllm:(kv_cache_usage_perc|num_preemptions_total|num_requests_running|num_requests_waiting|generation_tokens_total|prompt_tokens_total)\{" | sed "s/^/$(date +%s) /" >> $OUT/metrics_series.txt
    sleep 30
  done
  wait $CP 2>/dev/null; [ -s $OUT/metrics_end.txt ] || curl -s http://127.0.0.1:18091/metrics > $OUT/metrics_end.txt
  sudo -n docker rm -f memhole-adm >/dev/null 2>&1
done
echo ok > $ROOT/DONE
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
