#!/bin/bash
# moeprune J7c (2026-10-22): evalcand accuracy (1 sample, seed 3, 16k cap; bf16, paired with rl_eval_20261020) of the
# full-attention RL control after 20 steps, decoded with the window W2048 and with full attention, plus step 10 under
# the window. Compare with the window-trained run: W2048 25.4 % / full 40.4 % (pre-RL 17.9 / 32.9). ~1 h. Resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
RL=$MP/runs/rl_fullctl_20261022; [ -s $RL/DONE ] || { echo "control RL not done"; exit 1; }
source $RL/setup.sh
NAME=rl_fullctl_eval_20261022; OUT=$MP/runs/$NAME; mkdir -p $OUT
sched "START moeprune $NAME (accuracy of the full-attention RL control, window and full, ~1 h, preemptible)"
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
arm fullctl20_window $MP/models/q36-rswa$W $RL/merged_step20.safetensors
arm fullctl20_full $BASE $RL/merged_step20.safetensors
arm fullctl10_window $MP/models/q36-rswa$W $RL/merged_step10.safetensors
claimed && rc=75 || { echo ok > $OUT/DONE; rc=0; }
sched "FINISH moeprune $NAME rc=$rc"
