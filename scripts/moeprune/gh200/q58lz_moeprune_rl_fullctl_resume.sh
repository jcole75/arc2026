#!/bin/bash
# moeprune J6c (2026-10-22): FULL-ATTENTION RL CONTROL for the memory-hole RL. Same start (search 50 % mask + router KD),
# tasks, sampling, LoRA and lr 1e-5 as rl_memhole_20261020, 20 steps, but rollouts and training with full attention
# (vLLM on the plain checkpoint; trainer --W 1000000 = no window). The window run improved W2048 and full attention by
# the same +7.5 (gap unchanged); this tells whether training UNDER the window matters for windowed decoding (eval:
# q58m_fullctl decodes this model with W2048 and with full attention). ~11 h; preemptible/resumable (per-step checkpoints).
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
WIN=$MP/runs/rl_memhole_20261020; NAME=rl_fullctl_20261022; OUT=$MP/runs/$NAME; mkdir -p $OUT
[ -s $OUT/setup.sh ] || { cp $WIN/setup.sh $WIN/rl_tasks.json $OUT/ || exit 1; }
source $OUT/setup.sh; cat $OUT/setup.sh
sched "START moeprune $NAME (full-attention RL control, 20 steps on $(basename $KDDIR), ~11 h, preemptible/resumable; containers memhole-moeprune + memhole-moeprune-hf)"
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching --enable-sleep-mode --worker-extension-cls moeprune.vllm_ext.ArcWeightSync"
SEQS=256 GPU_UTIL=0.90 serve $BASE q36 $OUT -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/src \
  -e ARC_MOE_MASK=$KDDIR/mask.json -e ARC_MOE_ROUTER=$KDDIR/routers.safetensors || { sched "FAIL moeprune $NAME (serve)"; exit 1; }
curl -sf -X POST "http://127.0.0.1:$PORT/sleep?level=1" && echo slept
hfjob $NAME $OUT/rl_$(date +%H%M).log /src/moeprune/rl_memhole.py --model $BASE --mask $KDDIR/mask.json --routers $KDDIR/routers.safetensors \
  --server http://127.0.0.1:$PORT --challenges $PANELS/calib_challenges.json --solutions $PANELS/calib_solutions.json \
  --tasks $OUT/rl_tasks.json --out $OUT --W 1000000 --steps 20 --tasks-per-step 32 --n 8 --max-tokens 16384 --lr 1e-5; rc=$?
stop_server $OUT
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune $NAME rc=$rc"
