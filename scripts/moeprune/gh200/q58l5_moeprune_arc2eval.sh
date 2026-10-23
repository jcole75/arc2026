#!/bin/bash
# moeprune (2026-10-22, user request): ARC-AGI-2 public eval (120 tasks = 172 outputs, attempt 1, seed 3, 32k cap,
# thinking) for Qwen3.6-35B-A3B: base | 50 % search mask + router KD | + RL adapter step 20 (full attention and W2048).
# All bf16 (the RL weights need the sync extension). Panels: panels/arc2eval_*.json (one entry per test output).
# ~2 h. Resumable per arm.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
RL=$MP/runs/rl_memhole_20261020; source $RL/setup.sh
NAME=arc2eval_20261023; OUT=$MP/runs/$NAME; mkdir -p $OUT
sched "START moeprune $NAME (ARC-AGI-2 eval120: base / pruned+KD / +RL adapter, bf16, 32k cap, ~2 h, preemptible)"
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching --worker-extension-cls moeprune.vllm_ext.ArcWeightSync"
export MAXLEN=40960
arm() {  # arm NAME MODEL_DIR MERGED_FILE|none [mask env args...]
  local AN=$1 MD=$2 MF=$3; shift 3; local AO=$OUT/$AN; mkdir -p $AO
  [ -s $AO/DONE ] && return 0; claimed && return 75
  serve $MD q36 $AO -e ARC_RSWA_HEAD=0 -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/src "$@" || { echo "serve fail $AN" >> $OUT/arms.log; return 1; }
  if [ "$MF" != none ]; then curl -sf -X POST http://127.0.0.1:$PORT/collective_rpc -H 'Content-Type: application/json' \
    -d "{\"method\": \"arc_load\", \"args\": [\"$MF\"]}" > $AO/sync.json || { stop_server $AO; return 1; }; fi
  gen $AO/evalcand.jsonl arc2eval 1 32768 q36 --seed 3; local r=$?
  stop_server $AO; [ $r -eq 0 ] && echo ok > $AO/DONE; echo "$AN rc=$r" >> $OUT/arms.log; return $r
}
M="-e ARC_MOE_MASK=$KDDIR/mask.json -e ARC_MOE_ROUTER=$KDDIR/routers.safetensors"
arm base $BASE none
arm kd $BASE none $M
arm rl20_full $BASE $RL/merged_step20.safetensors $M
arm rl20_window $MP/models/q36-rswa$W $RL/merged_step20.safetensors $M
claimed && rc=75 || { echo ok > $OUT/DONE; rc=0; }
sched "FINISH moeprune $NAME rc=$rc"
