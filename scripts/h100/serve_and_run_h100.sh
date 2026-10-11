#!/bin/bash
# Generic arm runner for the H100 burst machine: serve the Kaggle build (vLLM 0.30 + patches) with optional flags, run
# direct_arm.py on eval120 attempt 1, write START/FINISH lines to /home/ubuntu/H100_SCHEDULE.md.
# usage: serve_and_run_h100.sh NAME "EXTRA_SERVER_FLAGS" "EXTRA_ENV (-e K=V ...)" "EXTRA_CLIENT_FLAGS"
set -u
NAME=$1; SFLAGS=${2:-}; SENV=${3:-}; CFLAGS=${4:-}
S=/home/ubuntu/arc2026-staged; M=/home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4; OUT=/home/ubuntu/runs/$NAME; SCHED=/home/ubuntu/H100_SCHEDULE.md
mkdir -p $OUT; exec 9>/home/ubuntu/h100_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: START $NAME" >> $SCHED
sudo docker rm -f arm >/dev/null 2>&1
sudo docker run -d --name arm --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 -e ARC_RSWA_PREFIX_CAP=16384 $SENV \
  -v $S:/arc -v /home/ubuntu/models:/home/ubuntu/models --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $M --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 38654705664 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --no-enable-prefix-caching --mamba-ssm-cache-dtype float32 \
  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}' $SFLAGS" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo docker ps -q -f name=arm | grep -q .; then sudo docker logs arm > $OUT/server_fail.log 2>&1; sudo docker rm -f arm; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
sudo docker logs arm 2>&1 | grep -o "GPU KV cache size: [0-9,]* tokens" | head -1 > $OUT/kv_pool.txt
python3 $S/direct_arm.py --challenges $S/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
  --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $S/arcprize_system_prompt.txt --deadline-seconds 30000 --save-traces $CFLAGS > $OUT/direct.log 2>&1
sudo docker logs arm > $OUT/server.log 2>&1; sudo docker rm -f arm >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: FINISH $NAME" >> $SCHED
