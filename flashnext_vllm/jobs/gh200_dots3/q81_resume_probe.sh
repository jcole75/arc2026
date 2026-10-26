#!/bin/bash
# dots3 REAP96 resume-yield probe (coordinator 10-26 17:25 CT, after Jack's pushback): re-serve dots3-keep96-reapsum-int4 with
# q80's recipe (131k context so 64k reasoning + prompt + 32k room fits; 4 lanes, the KV pool holds ~3-4 such sequences),
# resume a seeded subset of q80's 45 capped traces from their cap point with +32k room, score. FN's first resume yields
# 0.16-0.18 correct per try (sph-resume: 0.167 over 60). Stops by STOP_CT (19:40) so ARC-3 has the GPU at 20:00.
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; W=/home/ubuntu/runs/dots3_resume_probe; mkdir -p $W
PORT=18094; C=arc2-dots3-probe; IMG=vllm/vllm-openai:v0.30.0; M=/home/ubuntu/models/dots3-keep96-reapsum-int4
Q80=/home/ubuntu/runs/dots3_panel/run_reapsum; STOP_CT=${STOP_CT:-19:40}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
step() { echo "$(ct) $*" | tee -a $W/steps.txt; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock -n 9 || { echo "GPU lock held"; exit 75; }
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
NAME=dots3_resume_probe_$(TZ=America/Chicago date +%Y%m%d_%H%M)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3 keep96 reapsum resume-yield probe, 24 of 45 capped q80 traces +32k, 4 lanes; container $C port $PORT; stops by $STOP_CT)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
sudo -n docker rm -f $C >/dev/null 2>&1
sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v $M:/models/m:ro \
  --entrypoint python3 $IMG -m vllm.entrypoints.openai.api_server --model /models/m --served-model-name dots3 --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size 1 --max-model-len 131072 --max-num-seqs 4 --gpu-memory-utilization 0.85 --max-num-batched-tokens 4096 \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' > $W/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 1500 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $W/serve_fail.log 2>&1; step "serve FAILED"; exit 1; fi; done
step "served in $(( $(date +%s) - T0 )) s; $(sudo -n docker logs $C 2>&1 | grep -E 'GPU KV cache size' | sed 's/.*\] //' | head -1)"
LEFT=$(( $(TZ=America/Chicago date -d "today $STOP_CT" +%s) - $(date +%s) ))
( python3 $R/resume_probe.py --traces $Q80/traces --records $Q80/records.jsonl --solutions $R/eval_solutions.json \
    --base http://127.0.0.1:$PORT --model dots3 --out $W/run --room 32768 --context 131072 --lanes 4 --limit 24 --subset-seed 1 \
    --deadline-seconds $(( LEFT > 900 ? LEFT - 900 : 60 )) ) > $W/client.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  claimed && { kill $CP; step "stopped for ARC-3 claim"; break; }
  [ $(( $(TZ=America/Chicago date -d "today $STOP_CT" +%s) - $(date +%s) )) -le 0 ] && { kill $CP; step "stopped at $STOP_CT"; break; }
  sleep 30; done
wait $CP 2>/dev/null
sudo -n docker logs $C > $W/server.log 2>&1
step "done: $(cat $W/run/summary.json 2>/dev/null | tr -d '\n' || echo 'no summary')"
