#!/bin/bash
# dots3-note-prev REAP capture on the GH200 (10-26): unpruned FP8 (CPU offload) served by vLLM 0.30 with our plugin wheel's
# reap_capture (ARC2_FNX_REAP_CAPTURE, --enforce-eager), direct_arm on ARC-2 TRAINING targets (fnx_reap's 200), then reap_score.py
# (FP8 block dequant) on the GPU after the server stops.  Stops at an ARC-3 claim.  Start: bash q74_dots3_reap_capture.sh
# env: CAP (max tokens, 16384), WINDOW_MIN (client minutes, 150), LANES (16), MAXROWS (36000), STRIDE (16), OFFLOAD (215)
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; M=/home/ubuntu/models/dots3-note-prev-fp8
NAME=dots3_reap_capture_$(TZ=America/Chicago date +%Y%m%d_%H%M); OUT=/home/ubuntu/runs/$NAME; mkdir -p $OUT/capture $OUT/client
PORT=18096; C=arc2-dots3-reap; IMG=vllm/vllm-openai:v0.30.0
ct() { TZ=America/Chicago date '+%F %H:%M'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(ct) ARC-2: START $NAME (dots3 REAP capture on training tasks, then reap_score; container $C port $PORT)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(ct) ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
sudo -n docker rm -f $C >/dev/null 2>&1
sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e ARC2_FNX_REAP_CAPTURE=$OUT/capture -e ARC2_FNX_REAP_STRIDE=${STRIDE:-16} -e ARC2_FNX_REAP_MAX=${MAXROWS:-36000} \
  -v $M:/models/dots3:ro -v $R:$R:ro -v $OUT:$OUT --entrypoint bash $IMG -c "pip install -q --no-deps $R/arc2_fnx_plugins-*.whl && \
  exec python3 -m vllm.entrypoints.openai.api_server --model /models/dots3 --served-model-name dots3 --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size 1 --cpu-offload-gb ${OFFLOAD:-215} --max-model-len 98304 --max-num-seqs ${LANES:-16} --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{\"image\":0,\"video\":0,\"audio\":0}' --enforce-eager" > $OUT/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
  if [ $(( $(date +%s) - T0 )) -gt 3600 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then
    sudo -n docker logs $C > $OUT/server_fail.log 2>&1; echo "$(ct) serve failed" >> $OUT/steps.txt; exit 1; fi; done
echo "$(ct) server ready $(( $(date +%s) - T0 )) s" >> $OUT/steps.txt
sudo -n docker logs $C 2>&1 | grep -i "REAP capture" | tail -1 >> $OUT/steps.txt
( python3 $R/direct_arm.py --challenges $R/arc-agi-2_training_challenges.json --targets $R/reap_targets.json --out $OUT/client \
    --base-url http://127.0.0.1:$PORT --model dots3 --effort xhigh --max-tokens ${CAP:-16384} --attempts 1 --concurrency ${LANES:-16} \
    --chain-tests --context-tokens 49152 --seed-base 20261026 --template $R/arcprize_system_prompt.txt \
    --deadline-seconds $(( ${WINDOW_MIN:-150} * 60 )) --resume ) > $OUT/client.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  claimed && { kill $CP; echo "$(ct) stopped for ARC-3 claim" >> $OUT/steps.txt; break; }
  rows=$(python3 -c "import json;print(min(json.load(open('$OUT/capture/progress.json'))['rows'].values()))" 2>/dev/null || echo 0)
  [ "${rows:-0}" -ge ${MAXROWS:-36000} ] && { kill $CP; echo "$(ct) capture full ($rows rows/layer)" >> $OUT/steps.txt; break; }
  sleep 60; done
wait $CP 2>/dev/null
sudo -n docker logs $C > $OUT/server.log 2>&1
sudo -n docker stop -t 120 $C >/dev/null 2>&1   # atexit flush of the last capture chunks
sudo -n docker rm -f $C >/dev/null 2>&1
echo "$(ct) capture done: $(ls $OUT/capture | wc -l) files, $(du -sh $OUT/capture | cut -f1)" >> $OUT/steps.txt
claimed && exit 75
sudo -n docker run --rm --name $C --gpus all --ipc=host -v $M:/models/dots3:ro -v $R:$R:ro -v $OUT:$OUT --entrypoint python3 $IMG \
  $R/reap_score.py --model /models/dots3 --capture $OUT/capture --out $OUT/reap --device cuda > $OUT/reap_score.log 2>&1
echo "$(ct) reap_score rc=$?" >> $OUT/steps.txt
