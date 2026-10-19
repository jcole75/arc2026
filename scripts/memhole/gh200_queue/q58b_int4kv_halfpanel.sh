#!/bin/bash
# 4-bit KV accuracy/pool test for the 27B (Son's ARC-3 lesson, 10-19): NVFP4 27B (Kaggle model), vLLM 0.30, Triton
# attention for main + MTP-2 drafter in both arms, same 28 GiB KV budget. Arms: fp8 (fp8_e4m3) vs int4_per_token_head.
# 86 half-panel outputs (same as the adapter tests; NVFP4 base there = 44), xhigh, 245k cap, 12 streams. Records the
# KV pool size per arm, generation tokens and preemptions. ~5-6 h; preemptible on ARC-3 claims.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
TG=$A/models/null_lora_r16_from_c1f/half_panel_targets.json; NAME=int4kv_halfpanel86_eval120_gh200_20261019; ROOT=$A/runs/$NAME; mkdir -p $ROOT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (27B NVFP4 fp8 vs int4_per_token_head KV, 86 outputs x 2 arms, ~5-6 h, preemptible; container memhole-kv4 port 18092)" >> $SCHED
for ARM in fp8 int4; do
  claimed && break
  OUT=$ROOT/$ARM; mkdir -p $OUT
  case $ARM in fp8) KV=fp8_e4m3;; int4) KV=int4_per_token_head;; esac
  sudo -n docker rm -f memhole-kv4 >/dev/null 2>&1
  sudo -n docker run -d --name memhole-kv4 --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18092 --max-model-len 262144 \
    --kv-cache-memory-bytes 30064771072 --max-num-batched-tokens 8192 --max-num-seqs 12 --reasoning-parser qwen3 \
    --quantization compressed-tensors --no-enable-prefix-caching --kv-cache-dtype $KV --mamba-ssm-cache-dtype float32 \
    --attention-backend TRITON_ATTN \
    --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"attention_backend\":\"TRITON_ATTN\"}'" > $OUT/docker_run.out
  T0=$(date +%s); until curl -sf http://127.0.0.1:18092/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole-kv4 | grep -q .; then
      sudo -n docker logs memhole-kv4 > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole-kv4
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME $ARM (serve)" >> $SCHED; continue 2; fi; done
  sudo -n docker logs memhole-kv4 2>&1 | grep -E "GPU KV cache size|kv_cache_dtype|Using .* backend" | head -5 > $OUT/kv_pool.txt
  curl -s http://127.0.0.1:18092/metrics > $OUT/metrics_start.txt
  python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --targets $TG --out $OUT --base-url http://127.0.0.1:18092 \
    --model qwen38-nvfp4 --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 12 --seed-base 20261019 \
    --template $D/arcprize_system_prompt.txt --save-traces > $OUT/direct.log 2>&1 & CP=$!
  while kill -0 $CP 2>/dev/null; do claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }; sleep 30; done
  wait $CP 2>/dev/null; curl -s http://127.0.0.1:18092/metrics > $OUT/metrics_end.txt
  sudo -n docker rm -f memhole-kv4 >/dev/null 2>&1
done
echo ok > $ROOT/DONE
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
