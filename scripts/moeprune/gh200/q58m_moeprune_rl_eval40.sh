#!/bin/bash
# moeprune J7b (2026-10-22): evalcand accuracy (1 sample, seed 3, 16k cap; paired with J5 / J7) of the RL continuation:
#   rl30_window / rl40_window   after 30 / 40 RL steps, under the window W
#   rl40_full                   after 40 RL steps, full attention
# bf16 serving like J7 (RL weights pushed via the weight-sync extension). ~1 h. Resumable per arm.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
RL=$MP/runs/rl_memhole_20261020; LAST=$(ls $RL | sed -n 's/^merged_step\([0-9]*\).safetensors$/\1/p' | sort -n | tail -1)
[ "${LAST:-0}" -gt 20 ] || { echo "no RL checkpoint past step 20"; exit 1; }
source $RL/setup.sh
NAME=rl_eval40_20261022; OUT=$MP/runs/$NAME; mkdir -p $OUT
sched "START moeprune $NAME (evalcand accuracy of the 30/40-step RL model, window and full attention, ~1 h, preemptible)"
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching --worker-extension-cls moeprune.vllm_ext.ArcWeightSync"
arm() {  # arm NAME MODEL_DIR MERGED_FILE
  local AN=$1 MD=$2 MF=$3; local AO=$OUT/$AN; mkdir -p $AO
  [ -s $AO/DONE ] && return 0; claimed && return 75
  serve $MD q36 $AO -e ARC_RSWA_HEAD=0 -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/src -e ARC_MOE_MASK=$KDDIR/mask.json \
    -e ARC_MOE_ROUTER=$KDDIR/routers.safetensors || { echo "serve fail $AN" >> $OUT/arms.log; return 1; }
  curl -sf -X POST http://127.0.0.1:$PORT/collective_rpc -H 'Content-Type: application/json' \
    -d "{\"method\": \"arc_load\", \"args\": [\"$MF\"]}" > $AO/sync.json || { stop_server $AO; return 1; }
  gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; local r=$?
  stop_server $AO; [ $r -eq 0 ] && echo ok > $AO/DONE; echo "$AN rc=$r" >> $OUT/arms.log; return $r
}
arm rl${LAST}_window $MP/models/q36-rswa$W $RL/merged_step$LAST.safetensors
arm rl${LAST}_full $BASE $RL/merged_step$LAST.safetensors
[ -s $RL/merged_step30.safetensors ] && [ $LAST -ne 30 ] && arm rl30_window $MP/models/q36-rswa$W $RL/merged_step30.safetensors
claimed && rc=75 || { echo ok > $OUT/DONE; rc=0; }
sched "FINISH moeprune $NAME rc=$rc"
