#!/bin/bash
# Flash-Next NVFP4 (primitive-ai) ARC-2 accuracy test on the dev40 slice, GH200, using ARC-3's serve recipe under our
# own container name/port/lock (their scripts untouched). Direct grid, xhigh, 100k cap, 3 streams (KV ~310k tokens),
# model's own sampling defaults (no --generation-config vllm). Accuracy test only (decode here ~3x slower than
# Kaggle SGLang per ARC-3). Wall cap 3.5 h; preemptible on an ARC-3 claim.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm
B=/home/ubuntu/arc3-agent-research-20260925
NAME=direct_xhigh_a1_flashnext_nvfp4_dev40_seed2_gh200_20261014; OUT=$A/runs/$NAME; mkdir -p $OUT; PORT=18082; C=memhole-flash
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (Flash-Next ARC-2 accuracy test, dev40 seed 2, ~3 h, preemptible; container $C port $PORT)" >> $SCHED
sudo -n docker rm -f $C >/dev/null 2>&1
sudo -n docker run -d --name $C --gpus all --ipc=host --network host --cap-add SYS_PTRACE \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800 \
  -v $B/models/flash-next-nvfp4-e1b0da67618c:/models/base:ro \
  -v $B/protocol/connector_mrv2.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/ple_offload/connector.py:ro \
  -v $B/flash-vllm-cache:/root/.cache/vllm \
  vllm/vllm-openai@sha256:3b0e188ffceb3d07e09c3cb5215433a0020eacf02d7f882ed3a8bfd15454477e \
  --model /models/base --tokenizer /models/base --host 127.0.0.1 --port $PORT --dtype bfloat16 \
  --served-model-name primitive-ai/Qwen3.8-Flash-Next-NVFP4 --distributed-executor-backend mp \
  --max-model-len 139264 --max-num-seqs 3 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 \
  --enable-chunked-prefill --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":{"count":999,"width":256,"height":256},"video":0}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}' --cpu-offload-gb 16 > $OUT/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then
    sudo -n docker logs $C > $OUT/server_fail.log 2>&1; sudo -n docker rm -f $C; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
curl -s http://127.0.0.1:$PORT/v1/models > $OUT/models.json; curl -s http://127.0.0.1:$PORT/metrics > $OUT/metrics_start.txt
HARD=$(( $(date +%s) + 12600 ))
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --targets $D/dev40_targets_20261013.json --out $OUT \
  --base-url http://127.0.0.1:$PORT --model primitive-ai/Qwen3.8-Flash-Next-NVFP4 --effort xhigh --max-tokens 102400 \
  --attempts 1 --seed-base 20261014 --concurrency 3 --chain-tests --context-tokens 139264 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds 10800 --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/direct.log; break; }
  [ $(date +%s) -ge $HARD ] && { kill $CP; echo "stopped at the wall cap" >> $OUT/direct.log; break; }
  sleep 30; done
wait $CP 2>/dev/null; curl -s http://127.0.0.1:$PORT/metrics > $OUT/metrics_end.txt
sudo -n docker logs $C > $OUT/server.log 2>&1; sudo -n docker rm -f $C >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
