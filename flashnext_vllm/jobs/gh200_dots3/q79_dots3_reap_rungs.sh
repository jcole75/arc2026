#!/bin/bash
# dots3 REAP-mask rungs (10-26): score uniform REAP masks against the bias masks at the same K on q78's keep192-sampled traces with the
# FP8 teacher log-probs q78 recorded (less confounded than q77's keep96 traces).  RUNGS="reapsum:160 reapsum:128 reapsum:96 bias:160 ..."
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; SRC=/home/ubuntu/models/dots3-note-prev-fp8
WS=/home/ubuntu/runs/dots3_reap; W=$WS/rungs; mkdir -p $W; NAME=dots3_reap_rungs_$(TZ=America/Chicago date +%Y%m%d_%H%M)
PORT=18098; C=arc2-dots3-rungs; IMG=vllm/vllm-openai:v0.30.0
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
step() { echo "$(ct) $*" | tee -a $W/steps.txt; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
[ -s $WS/seqs.json ] && [ -s $WS/teacher.json ] || { echo "q78 outputs missing"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3 REAP vs bias mask rungs: ${RUNGS:-reapsum:160 reapsum:128 reapsum:96 bias:160 bias:128 bias:96}; container $C)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
DK="sudo -n docker run --rm --gpus all --ipc=host -v /home/ubuntu/models:/home/ubuntu/models -v $R:$R:ro -v $WS:$WS --entrypoint python3 $IMG"
CL="sudo -n docker run --rm --network host -v $R:$R:ro -v $WS:$WS --entrypoint python3 $IMG $R/kl_dots3.py"
serve() {
  sudo -n docker rm -f $C >/dev/null 2>&1
  sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v $1:/models/m:ro --entrypoint python3 $IMG -m vllm.entrypoints.openai.api_server --model /models/m --served-model-name dots3 \
    --host 127.0.0.1 --port $PORT --tensor-parallel-size 1 --cpu-offload-gb $2 --max-model-len 65536 --max-num-seqs 16 \
    --gpu-memory-utilization 0.85 --max-num-batched-tokens 4096 --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' > $W/docker_run.out 2>&1
  T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $W/serve_fail_$(basename $1).log 2>&1; return 1; fi; done
}
for rung in ${RUNGS:-reapsum:160 reapsum:128 reapsum:96 bias:160 bias:128 bias:96}; do
  claimed && { step "ARC-3 claim: stopping before $rung"; exit 75; }
  crit=${rung%%:*}; K=${rung##*:}; tag=${crit}_$K
  [ -s $W/kl_$tag.json ] && continue
  if [ $crit = bias ]; then P4=/home/ubuntu/models/dots3-keep$K-int4
  else
    P4=/home/ubuntu/models/dots3-keep$K-$crit-int4; PF=/home/ubuntu/models/dots3-keep$K-$crit-fp8
    if [ ! -f $P4/CONVERT_RECEIPT.json ]; then
      [ -f $PF/PRUNE_RECEIPT.json ] || python3 $R/prune_experts.py $SRC $WS/masks/keep${K}_${crit}_uniform.json $PF > $W/prune_$tag.log 2>&1 || { step "prune $tag FAILED"; continue; }
      $DK $R/convert_fp8_moe_to_wna16.py $PF $P4 --bits 4 --group 128 --device cuda > $W/convert_$tag.log 2>&1 || { step "convert $tag FAILED"; continue; }
      rm -rf $PF
    fi
  fi
  [ -f $P4/CONVERT_RECEIPT.json ] || { step "$tag: no model at $P4"; continue; }
  OFF=$(python3 -c "print(max(0, int($K * 45 * 23.6e6 * 0.5 / 1e9 + 14 - 68)))")
  serve $P4 $OFF || { step "serve $tag FAILED"; continue; }
  $CL score http://127.0.0.1:$PORT dots3 $WS/seqs.json $W/student_$tag.json >> $W/score.log 2>&1
  sudo -n docker logs $C > $W/server_$tag.log 2>&1; sudo -n docker rm -f $C >/dev/null 2>&1
  $CL kl $WS/teacher.json $W/student_$tag.json > $W/kl_$tag.json 2>&1; step "$tag: $(cat $W/kl_$tag.json)"
done
