#!/bin/bash
# dots3-note-prev FP8 (unpruned) on the GH200 (10-26, Jack: ARC Prize verified 76.8 % on ARC-2; test the version that is
# not quantized/pruned first). vLLM 0.30 (aarch64 image), TP1, weights partly offloaded to the Grace CPU memory over C2C
# (298 GB of FP8 on a 96 GB GPU), text only. Runs our panel_v60 control (seed 20261031, 64k cap, xhigh, chain tests,
# ARC Prize prompt), the same settings as the FN harness controls (FN keep256 RTX: 17 and 13 of 60).
# Start (tmux, as ubuntu): bash q73_dots3_fp8_panel.sh ; DOTS_OFFLOAD (GB, default 215), DOTS_LANES (16), DOTS_HOURS (7)
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm; R=/home/ubuntu/arc2026-staged/hv_20261025
NAME=dots3_fp8_panel_gh200_20261026; OUT=$A/runs/$NAME; mkdir -p $OUT; PORT=18095; C=arc2-dots3
LANES=${DOTS_LANES:-16}
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3-note-prev FP8 unpruned, CPU offload ${DOTS_OFFLOAD:-215} GB, $LANES lanes, panel_v60; container $C port $PORT)" >> $SCHED
sudo -n docker rm -f $C >/dev/null 2>&1
for i in $(seq 40); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 15; done
sudo -n docker run -d --name $C --gpus all --ipc=host --network host \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v /home/ubuntu/models/dots3-note-prev-fp8:/models/dots3:ro \
  vllm/vllm-openai:v0.30.0 --model /models/dots3 --served-model-name dots3 --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size 1 --cpu-offload-gb ${DOTS_OFFLOAD:-215} --max-model-len 98304 --max-num-seqs $LANES \
  --gpu-memory-utilization 0.92 --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' > $OUT/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
  if [ $(( $(date +%s) - T0 )) -gt 3600 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then
    sudo -n docker logs $C > $OUT/server_fail.log 2>&1; sudo -n docker rm -f $C
    echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
echo "server ready after $(( $(date +%s) - T0 )) s" > $OUT/ready.txt
HARD=$(( $(date +%s) + ${DOTS_HOURS:-7} * 3600 ))
( python3 $R/direct_arm.py --challenges $R/arc-agi-2_evaluation_challenges.json --targets $R/panel_v60.json \
    --out $OUT/v_C0_control --base-url http://127.0.0.1:$PORT --model dots3 --effort xhigh --max-tokens 65536 \
    --attempts 1 --concurrency $LANES --chain-tests --context-tokens 98304 --seed-base 20261031 \
    --template $R/arcprize_system_prompt.txt --resume --save-traces ) > $OUT/v_C0_control.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/stop.log; break; }
  [ $(date +%s) -ge $HARD ] && { kill $CP; echo "stopped at the wall cap" >> $OUT/stop.log; break; }
  sleep 30; done
sudo -n docker logs $C > $OUT/server.log 2>&1; sudo -n docker rm -f $C >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE $NAME done (GPU free)" >> $SCHED
