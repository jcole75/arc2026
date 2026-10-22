#!/bin/bash
# moeprune (2026-10-21 20:20): end-to-end router KD with the logit term only (--local-weight 0) on the REAP uniform 50 %
# mask, + its evalcand arm (FP8, seed 3, paired with J5). Tells ARC-3 whether Flash-Next router KD needs the per-layer
# local term (which needs all experts resident) or the top-64 logit KD alone carries it. ~45 min. Resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; EV=$MP/runs/eval_20261020; M=$C/masks/uniform_reap_0.5.json
D=$K/uniform_reap_0.5_kdonly; mkdir -p $D
sched "START moeprune router_kdonly_20261021 (logit-only router KD + accuracy arm, ~45 min, preemptible)"
rc=0
if [ ! -s $D/routers.safetensors ]; then
  hfjob router_kdonly $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C --mask $M \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
    --steps 150 --tokens-per-step 32768 --eval-every 25 --lr 2e-5 --warmup 10 --local-weight 0; rc=$?
fi
AO=$EV/kd_uniform_reap_0.5_kdonly
if [ $rc -eq 0 ] && [ ! -s $AO/DONE ]; then
  mkdir -p $AO; export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching" SEQS=192 CONC=192
  if serve $FP8 q36 $AO -e ARC_MOE_MASK=$D/mask.json -e ARC_MOE_ROUTER=$D/routers.safetensors; then
    gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; rc=$?; stop_server $AO; [ $rc -eq 0 ] && echo ok > $AO/DONE
  else rc=1; fi
fi
sched "FINISH moeprune router_kdonly_20261021 rc=$rc"
