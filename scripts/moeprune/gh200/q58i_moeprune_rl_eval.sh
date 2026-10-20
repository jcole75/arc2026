#!/bin/bash
# moeprune J7 (2026-10-20): evalcand accuracy (1 sample, seed 3, 16k cap; paired with J5) of
#   kd_window    router-recovered pruned model under the window W (pre-RL baseline)
#   rl10_window / rl20_window   after 10 / 20 RL steps, under the window
#   rl20_full    after 20 RL steps, full attention (does window RL hurt ordinary decoding?)
# RL weights are pushed into the running server via the weight-sync extension. ~1 h.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
RL=$MP/runs/rl_memhole_20261020; [ -s $RL/DONE ] || { echo "J6 not done"; exit 1; }
source $RL/setup.sh
NAME=rl_eval_20261020; OUT=$MP/runs/$NAME; mkdir -p $OUT
sched "START moeprune $NAME (evalcand accuracy of the RL'd model, window and full attention, ~1.2 h, preemptible)"
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching --worker-extension-cls moeprune.vllm_ext.ArcWeightSync"
arm() {  # arm NAME MODEL_DIR MERGED_FILE|none
  local AN=$1 MD=$2 MF=$3; local AO=$OUT/$AN; mkdir -p $AO
  [ -s $AO/DONE ] && return 0; claimed && return 75
  serve $MD q36 $AO -e ARC_RSWA_HEAD=0 -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/src -e ARC_MOE_MASK=$KDDIR/mask.json \
    -e ARC_MOE_ROUTER=$KDDIR/routers.safetensors || { echo "serve fail $AN" >> $OUT/arms.log; return 1; }
  if [ "$MF" != none ]; then curl -sf -X POST http://127.0.0.1:$PORT/collective_rpc -H 'Content-Type: application/json' \
    -d "{\"method\": \"arc_load\", \"args\": [\"$MF\"]}" > $AO/sync.json || { stop_server $AO; return 1; }; fi
  gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; local r=$?
  stop_server $AO; [ $r -eq 0 ] && echo ok > $AO/DONE; echo "$AN rc=$r" >> $OUT/arms.log; return $r
}
arm kd_window $MP/models/q36-rswa$W none
arm rl20_window $MP/models/q36-rswa$W $RL/merged_step20.safetensors
arm rl20_full $BASE $RL/merged_step20.safetensors
arm rl10_window $MP/models/q36-rswa$W $RL/merged_step10.safetensors
arm kd_full_check $BASE none
claimed && rc=75 || { echo ok > $OUT/DONE; rc=0; }
sched "FINISH moeprune $NAME rc=$rc"
