#!/bin/bash
# dots3 prune knee ladder on the GH200 (Jack 10-26 09:15 "keep pruning until you find the knee"): bias-ranked uniform keepK, int4
# experts; quality = d_nll vs the unpruned FP8 teacher on 10 ARC-2 training traces sampled by keep96 (coordinator option a).
# Stages (each skipped when its output exists): A keep96 serves + generates the traces + scores them; B FP8 offload teacher scores;
# C per K in KS: mask -> prune -> int4 -> serve (offload only if needed) -> score -> d_nll.  usage: KS="192 160 128 64" bash q77...
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; SRC=/home/ubuntu/models/dots3-note-prev-fp8
W=/home/ubuntu/runs/dots3_knee; mkdir -p $W; NAME=dots3_knee_$(TZ=America/Chicago date +%Y%m%d_%H%M)
PORT=18098; C=arc2-dots3-knee; IMG=vllm/vllm-openai:v0.30.0
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
step() { echo "$(ct) $*" | tee -a $W/steps.txt; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3 prune knee ladder: K=${KS:-192 160 128 64}; container $C port $PORT)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
DK="sudo -n docker run --rm --gpus all --ipc=host -v /home/ubuntu/models:/home/ubuntu/models -v $R:$R:ro -v $W:$W --entrypoint python3 $IMG"
CL="sudo -n docker run --rm --network host -v $R:$R:ro -v $W:$W --entrypoint python3 $IMG $R/kl_dots3.py"
serve() {   # serve MODEL_DIR OFFLOAD_GB
  sudo -n docker rm -f $C >/dev/null 2>&1
  sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v $1:/models/m:ro --entrypoint python3 $IMG -m vllm.entrypoints.openai.api_server --model /models/m --served-model-name dots3 \
    --host 127.0.0.1 --port $PORT --tensor-parallel-size 1 --cpu-offload-gb $2 --max-model-len 65536 --max-num-seqs 16 \
    --gpu-memory-utilization ${UTIL:-0.85} --max-num-batched-tokens ${MBT:-4096} --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' > $W/docker_run.out 2>&1
  T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $W/serve_fail_$(basename $1).log 2>&1; return 1; fi; done
  step "served $(basename $1) offload $2 in $(( $(date +%s) - T0 )) s"
}
stop() { sudo -n docker logs $C > $W/server_$1.log 2>&1; sudo -n docker rm -f $C >/dev/null 2>&1; }
build() {   # build K -> /home/ubuntu/models/dots3-keepK-int4
  local K=$1 PF=/home/ubuntu/models/dots3-keep$1-fp8 P4=/home/ubuntu/models/dots3-keep$1-int4
  [ -f $P4/CONVERT_RECEIPT.json ] && return 0
  $DK $R/mask_by_bias.py $SRC $K $W/keep${K}_bias.json > $W/mask_$K.log 2>&1 || return 1
  [ -f $PF/PRUNE_RECEIPT.json ] || python3 $R/prune_experts.py $SRC $W/keep${K}_bias.json $PF > $W/prune_$K.log 2>&1 || return 1
  $DK $R/convert_fp8_moe_to_wna16.py $PF $P4 --bits 4 --group 128 --device cuda > $W/convert_$K.log 2>&1 || return 1
  rm -rf $PF   # the FP8 intermediate is no longer needed
  step "built keep$K int4 $(du -sh $P4 | cut -f1) rel_err $(python3 -c "import json;print(round(json.load(open('$P4/CONVERT_RECEIPT.json'))['expert_rel_err_mean'],4))")"
}
# A: keep96 generates the traces and scores them
if [ ! -s $W/student_96.json ]; then
  build 96 || { step "build 96 FAILED"; exit 1; }
  serve /home/ubuntu/models/dots3-keep96-int4 0 || { step "serve 96 FAILED"; exit 1; }
  [ -s $W/seqs.json ] || $CL gen http://127.0.0.1:$PORT dots3 $R/arc-agi-2_training_challenges.json $R/arcprize_system_prompt.txt \
     $R/reap_targets.json $W/seqs.json --n 10 --max-tokens 16384 >> $W/gen.log 2>&1
  step "gen: $(tail -1 $W/gen.log | cut -c1-200)"
  $CL score http://127.0.0.1:$PORT dots3 $W/seqs.json $W/student_96.json >> $W/score.log 2>&1; step "score 96: $(tail -1 $W/score.log)"
  stop 96
fi
claimed && exit 75
# B: FP8 teacher (CPU offload; prefill only)
if [ ! -s $W/teacher.json ]; then
  serve $SRC ${OFFLOAD_T:-215} || { step "serve teacher FAILED"; exit 1; }
  $CL score http://127.0.0.1:$PORT dots3 $W/seqs.json $W/teacher.json >> $W/score.log 2>&1; step "score teacher: $(tail -1 $W/score.log)"
  stop teacher
fi
$CL kl $W/teacher.json $W/student_96.json > $W/kl_96.json 2>&1; step "K=96: $(cat $W/kl_96.json)"
# C: the ladder
for K in ${KS:-192 160 128 64}; do
  claimed && exit 75
  [ -s $W/kl_$K.json ] && continue
  build $K || { step "build $K FAILED"; continue; }
  OFF=$(python3 -c "print(max(0, int($K * 45 * 23.6e6 * 0.5 / 1e9 + 14 - 68)))")
  serve /home/ubuntu/models/dots3-keep$K-int4 $OFF || { step "serve $K FAILED"; continue; }
  $CL score http://127.0.0.1:$PORT dots3 $W/seqs.json $W/student_$K.json >> $W/score.log 2>&1
  stop $K
  $CL kl $W/teacher.json $W/student_$K.json > $W/kl_$K.json 2>&1; step "K=$K: $(cat $W/kl_$K.json)"
done
